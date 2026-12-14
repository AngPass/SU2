/*!
 * \file CTurbSSTSolver.cpp
 * \brief Main subroutines of CTurbSSTSolver class
 * \author F. Palacios, A. Bueno
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "../../include/solvers/CTurbSSTSolver.hpp"
#include "../../include/solvers/CScalarSolver.inl"
#include "../../include/variables/CTurbSSTVariable.hpp"
#include "../../include/variables/CFlowVariable.hpp"
#include "../../include/numerics/turbulent/turb_sst_edge_flux.hpp"
#include "../../../Common/include/parallelization/omp_structure.hpp"
#include "../../../Common/include/toolboxes/geometry_toolbox.hpp"
#include "../../../Common/include/toolboxes/random_toolbox.hpp"


CTurbSSTSolver::CTurbSSTSolver(CGeometry *geometry, CConfig *config, const CSolver* flow_solver,
                               unsigned short iMesh)
    : CTurbSolver(geometry, config, flow_solver, true) {
  SU2_ZONE_SCOPED
  unsigned long iPoint;
  ifstream restart_file;
  string text_line;

  bool multizone = config->GetMultizone_Problem();
  sstParsedOptions = config->GetSSTParsedOptions();

  /*--- Dimension of the problem --> dependent on the turbulence model. ---*/

  nVar = 2;
  nPrimVar = 2;
  nPoint = geometry->GetnPoint();
  nPointDomain = geometry->GetnPointDomain();

  /*--- Initialize nVarGrad for deallocation ---*/

  nVarGrad = nVar;

  /*--- Define geometry constants in the solver structure ---*/

  nDim = geometry->GetnDim();
  nSymMat = 3 * (nDim - 1);

  /*--- Add Langevin equations if the Stochastic Backscatter Model is used ---*/

  if (config->GetSBSParam().StochasticBackscatter && config->GetSBSParam().stochSourceType == LANGEVIN) {
    nVar += 3;
    nVarGrad = nPrimVar = nVar;

    /*--- Only k and omega are MUSCL-reconstructed, not the Langevin variables. ---*/
  }

  /*--- Single grid simulation ---*/

  if (iMesh == MESH_0 || config->GetMGCycle() == MG_CYCLE::FULL) {

    /*--- Define some auxiliary vector related with the residual ---*/

    Residual_RMS.resize(nVar,0.0);
    Residual_Max.resize(nVar,0.0);
    Point_Max.resize(nVar,0);
    Point_Max_Coord.resize(nVar,nDim) = su2double(0.0);

    /*--- Initialization of the structure of the whole Jacobian ---*/

    if (rank == MASTER_NODE) cout << "Initialize Jacobian structure (SST model)." << endl;
    Jacobian.Initialize(nPoint, nPointDomain, nVar, nVar, true, geometry, config, ReducerStrategy);
    LinSysSol.Initialize(nPoint, nPointDomain, nVar, 0.0);
    LinSysRes.Initialize(nPoint, nPointDomain, nVar, 0.0);
    System.SetxIsZero(true);

    if (ReducerStrategy) {
      EdgeFluxes.Initialize(geometry->GetnEdge(), geometry->GetnEdge(), nVar, nullptr);
      EdgeFluxesDiff.Initialize(geometry->GetnEdge(), geometry->GetnEdge(), nVar, nullptr);
    }

    /*--- Initialize the BGS residuals in multizone problems. ---*/
    if (multizone){
      Residual_BGS.resize(nVar,0.0);
      Residual_Max_BGS.resize(nVar,0.0);
      Point_Max_BGS.resize(nVar,0);
      Point_Max_Coord_BGS.resize(nVar,nDim) = su2double(0.0);
    }

  }

  /*--- Initialize value for model constants ---*/
  constants[0] = 0.85;   //sigma_k1
  constants[1] = 1.0;    //sigma_k2
  constants[2] = 0.5;    //sigma_om1
  constants[3] = 0.856;  //sigma_om2
  constants[4] = 0.075;  //beta_1
  constants[5] = 0.0828; //beta_2
  constants[6] = 0.09;   //betaStar
  constants[7] = 0.31;   //a1
  if (sstParsedOptions.version == SST_OPTIONS::V1994){
    constants[8] = constants[4]/constants[6] - constants[2]*0.41*0.41/sqrt(constants[6]);  //alfa_1
    constants[9] = constants[5]/constants[6] - constants[3]*0.41*0.41/sqrt(constants[6]);  //alfa_2
    constants[10] = 20.0; // production limiter constant
  } else {
    /* SST-V2003 */
    constants[8] = 5.0 / 9.0;  //gamma_1
    constants[9] = 0.44;  //gamma_2
    constants[10] = 10.0; // production limiter constant
  }

  /*--- Far-field flow state quantities and initialization. ---*/
  su2double rhoInf, *VelInf, muLamInf, Intensity, viscRatio, muT_Inf;

  rhoInf    = config->GetDensity_FreeStreamND();
  VelInf    = config->GetVelocity_FreeStreamND();
  muLamInf  = config->GetViscosity_FreeStreamND();
  Intensity = config->GetTurbulenceIntensity_FreeStream();
  viscRatio = config->GetTurb2LamViscRatio_FreeStream();

  su2double VelMag2 = GeometryToolbox::SquaredNorm(nDim, VelInf);

  su2double kine_Inf  = 3.0/2.0*(VelMag2*Intensity*Intensity);
  su2double omega_Inf = rhoInf*kine_Inf/(muLamInf*viscRatio);

  /*--- Free-stream k and omega from SST_OPTIONS= TMR_FREESTREAM or SST_SUST_*_AMB, if set. ---*/
  if (config->GetSSTFreeStreamFromOptions()) {
    kine_Inf = config->GetTke_FreeStreamND();
    omega_Inf = config->GetOmega_FreeStreamND();
  }

  /*--- The free-stream k and omega set the initial field, far-field states, inlet profile defaults, fixed values,
   DLL limits and the ambient values of the sustaining terms. ---*/
  bool freeStreamUsed = !config->GetRestart() || sstParsedOptions.dll || sstParsedOptions.sust ||
                        config->GetInlet_Profile_From_File() || config->GetTurb_Fixed_Values();
  for (unsigned short iMarker = 0; iMarker < config->GetnMarker_All(); iMarker++)
    freeStreamUsed |= (config->GetMarker_All_KindBC(iMarker) == FAR_FIELD);

  if (freeStreamUsed && !(kine_Inf > 0.0 && omega_Inf > 0.0 && std::isfinite(SU2_TYPE::GetValue(kine_Inf)) &&
                          std::isfinite(SU2_TYPE::GetValue(omega_Inf)))) {
    SU2_MPI::Error("SST: the free-stream k and omega must be positive and finite.\n"
                   "Set FREESTREAM_TURBULENCEINTENSITY > 0 and FREESTREAM_TURB2LAMVISCRATIO > 0 with a nonzero\n"
                   "free-stream velocity (also needed by SST_OPTIONS= TMR_FREESTREAM). With zero free-stream velocity\n"
                   "(e.g. MACH_NUMBER= 0 with grid motion), use SST_OPTIONS= SUSTAINING with SST_SUST_TKE_AMB and\n"
                   "SST_SUST_OMEGA_AMB.", CURRENT_FUNCTION);
  }

  Solution_Inf[0] = kine_Inf;
  Solution_Inf[1] = omega_Inf;
  if (config->GetSBSParam().StochasticBackscatter && config->GetSBSParam().stochSourceType == LANGEVIN) {
    for (unsigned short iVar = 2; iVar < nVar; iVar++)
      Solution_Inf[iVar] = 0.0;
  }

  /*--- Constants to use for lower limit of turbulence variable. ---*/
  su2double Ck = config->GetKFactor_LowerLimit();
  su2double Cw = config->GetOmegaFactor_LowerLimit();

  /*--- Initialize lower and upper limits. ---*/
  if (sstParsedOptions.dll) {
    lowerlimit[0] = Ck * kine_Inf;
    lowerlimit[1] = Cw * omega_Inf;
  } else {
    lowerlimit[0] = 1.0e-10;
    lowerlimit[1] = 1.0e-4;
  }

  upperlimit[0] = 1.0e10;
  upperlimit[1] = 1.0e15;

  /*--- Eddy viscosity, initialized without stress limiter at the infinity ---*/
  muT_Inf = rhoInf*kine_Inf/omega_Inf;

  /*--- Initialize the solution to the far-field state everywhere. ---*/

  nodes = new CTurbSSTVariable(kine_Inf, omega_Inf, muT_Inf, nPoint, nDim, nVar, constants, config);
  SetBaseClassPointerToNodes();

  /*--- Ghost states for boundary conditions, sized to the largest marker (see BoundaryFluxResidual). ---*/
  unsigned long maxMarkerVertices = 0;
  for (unsigned long iMarker = 0; iMarker < nMarker; iMarker++)
    maxMarkerVertices = max(maxMarkerVertices, nVertex[iMarker]);
  ghostNodes = make_unique<CTurbSSTVariable>(kine_Inf, omega_Inf, muT_Inf, maxMarkerVertices, nDim, nVar, constants,
                                             config, true);

  /*--- MPI solution ---*/

  InitiateComms(geometry, config, MPI_QUANTITIES::SOLUTION_EDDY);
  CompleteComms(geometry, config, MPI_QUANTITIES::SOLUTION_EDDY);

  /*--- Reference RANS TKE (SBS_RANS_CONSTRAINT), finest mesh only. ---*/

  if (iMesh == MESH_0 && IsHybridRANSLES_SST(config->GetKind_HybridRANSLES()) && config->GetSBSParam().sbsRansConstraint) {
    const string filename = config->GetRead_Binary_Restart() ? "solution_flow_RANS.dat" : "solution_flow_RANS.csv";

    if (config->GetRead_Binary_Restart()) Read_SU2_Restart_Binary(geometry, config, filename);
    else Read_SU2_Restart_ASCII(geometry, config, filename);

    const auto fieldIt = find(fields.begin(), fields.end(), string("\"Turb_Kin_Energy\""));
    if (fieldIt == fields.end()) {
      SU2_MPI::Error("SBS_RANS_CONSTRAINT: field \"Turb_Kin_Energy\" not found in " + filename, CURRENT_FUNCTION);
    }
    const auto kineField = static_cast<unsigned short>(fieldIt - fields.begin()) - 1;

    unsigned long counter = 0;
    for (auto iPoint_Global = 0ul; iPoint_Global < geometry->GetGlobal_nPointDomain(); iPoint_Global++) {
      const auto iPoint_Local = geometry->GetGlobal_to_Local_Point(iPoint_Global);
      if (iPoint_Local > -1) {
        nodes->SetRANS_TKE(iPoint_Local, Restart_Data[counter*Restart_Vars[1] + kineField]);
        counter++;
      }
    }

    if (counter != nPointDomain) {
      SU2_MPI::Error(filename + " does not match the mesh file (SBS_RANS_CONSTRAINT)!", CURRENT_FUNCTION);
    }

    Restart_Vars = decltype(Restart_Vars){};
    Restart_Data = decltype(Restart_Data){};
  }

  /*--- Initialize quantities for SlidingMesh Interface ---*/

  SlidingState.resize(nMarker);
  SlidingStateNodes.resize(nMarker);

  for (unsigned long iMarker = 0; iMarker < nMarker; iMarker++) {
    if (config->GetMarker_All_KindBC(iMarker) == FLUID_INTERFACE) {
      SlidingState[iMarker].resize(nVertex[iMarker], nPrimVar+1) = nullptr;
      SlidingStateNodes[iMarker].resize(nVertex[iMarker],0);
    }
  }

  /*-- Allocation of inlets has to happen in derived classes (not CTurbSolver),
    due to arbitrary number of turbulence variables ---*/

  Inlet_TurbVars.resize(nMarker);
  for (unsigned long iMarker = 0; iMarker < nMarker; iMarker++) {
    Inlet_TurbVars[iMarker].resize(nVertex[iMarker],nVar);
    for (unsigned long iVertex = 0; iVertex < nVertex[iMarker]; ++iVertex) {
      Inlet_TurbVars[iMarker](iVertex,0) = kine_Inf;
      Inlet_TurbVars[iMarker](iVertex,1) = omega_Inf;
      if (config->GetSBSParam().StochasticBackscatter && config->GetSBSParam().stochSourceType == LANGEVIN)
        for (unsigned short iVar = 2; iVar < nVar; iVar++)
          Inlet_TurbVars[iMarker](iVertex, iVar) = 0.0;
    }
  }

  /*--- Store the initial CFL number for all grid points. ---*/

  const su2double CFL = config->GetCFL(MGLevel)*config->GetCFLRedCoeff_Turb();
  for (iPoint = 0; iPoint < nPoint; iPoint++) {
    nodes->SetLocalCFL(iPoint, CFL);
  }
  Min_CFL_Local = CFL;
  Max_CFL_Local = CFL;
  Avg_CFL_Local = CFL;

  CheckSBSSetup(config);

  /*--- Add the solver name. ---*/
  SolverName = "SST";

}

void CTurbSSTSolver::Preprocessing(CGeometry *geometry, CSolver **solver_container, CConfig *config,
         unsigned short iMesh, unsigned short iRKStep, unsigned short RunTime_EqSystem, bool Output) {
  SU2_ZONE_SCOPED
  SU2_OMP_SAFE_GLOBAL_ACCESS(config->SetGlobalParam(config->GetKind_Solver(), RunTime_EqSystem);)

  const auto kind_hybridRANSLES = config->GetKind_HybridRANSLES();

  /*--- Upwind second order reconstruction and gradients ---*/
  CommonPreprocessing(geometry, config, Output);

  /*--- Undivided Laplacian of the 4th order artificial dissipation of the Langevin equations. ---*/
  const auto& sbs = config->GetSBSParam();
  if (!Output && sbs.StochasticBackscatter && sbs.stochSourceType == LANGEVIN && sbs.SBS_Kappa4 > 0.0)
    SetUndivided_Laplacian(geometry, config);

  if (kind_hybridRANSLES != NO_HYBRIDRANSLES) {

    /*--- Set the vortex tilting coefficient at every node if required ---*/

    if (kind_hybridRANSLES == SST_EDDES){
      auto* flowNodes = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());

      SU2_OMP_FOR_STAT(omp_chunk_size)
      for (unsigned long iPoint = 0; iPoint < nPoint; iPoint++){
        auto Vorticity = flowNodes->GetVorticity(iPoint);
        auto VelGrad = flowNodes->GetGradient_Primitive(iPoint) + prim_idx.Velocity();
        auto Laminar_Viscosity = flowNodes->GetLaminarViscosity(iPoint);
        nodes->SetVortex_Tilting(iPoint, VelGrad, Vorticity, Laminar_Viscosity);
      }
      END_SU2_OMP_FOR
    }

    /*--- Compute the DES length scale on the domain points and send it to the halo points, as for SA.
     The EDDES length scale needs the full neighbourhood of the point, which halo points do not have. ---*/

    SetDES_LengthScale(solver_container, geometry, config);

    InitiateComms(geometry, config, MPI_QUANTITIES::DES_LENGTHSCALE);
    CompleteComms(geometry, config, MPI_QUANTITIES::DES_LENGTHSCALE);

    bool backscatter = config->GetSBSParam().StochasticBackscatter;
    bool backscatterInBox = config->GetSBSParam().StochBackscatterInBox;

    /*--- maxDelta must reach halo points for SetStochSourceMom, else it defaults to 0 there and divides by zero. ---*/
    if (backscatter) {
      InitiateComms(geometry, config, MPI_QUANTITIES::DES_FILTERWIDTH);
      CompleteComms(geometry, config, MPI_QUANTITIES::DES_FILTERWIDTH);
    }

    /*--- Only needed by backscatter/FILTER_STRESSES, not by every Hybrid RANS/LES run. ---*/
    if (backscatter || config->GetSBSParam().filterStresses) {
      InitiateComms(geometry, config, MPI_QUANTITIES::LES_SENSOR);
      CompleteComms(geometry, config, MPI_QUANTITIES::LES_SENSOR);
    }

    /*--- Compute source terms for Langevin equations ---*/

    unsigned long innerIter = config->GetInnerIter();
    if (backscatter && innerIter==0) {
      /*--- Once per time step, to follow a moving grid. ---*/
      if (backscatterInBox) SetBackscatterInBox(config, geometry);

      InitiateComms(geometry, config, MPI_QUANTITIES::MEAN_TKE);
      CompleteComms(geometry, config, MPI_QUANTITIES::MEAN_TKE);

      /*--- The modeled fraction is also read at halo points. ---*/
      if (config->GetSBSParam().dampTimeFiltering || config->GetSBSParam().dampStochTerm) {
        InitiateComms(geometry, config, MPI_QUANTITIES::MODELED_FRACTION);
        CompleteComms(geometry, config, MPI_QUANTITIES::MODELED_FRACTION);
      }

      SetLangevinSourceTerms(config, geometry);
      const unsigned short maxIter = config->GetSBSParam().SBS_maxIterSmooth;
      if (maxIter > 0) SmoothLangevinSourceTerms(config, geometry);
      if (config->GetSBSParam().stochSourceType == WHITE_NOISE) ScaleWhiteNoise(geometry, solver_container, config);

      /*--- The final (smoothed and rescaled) source is computed on domain points only, but with
            WHITE_NOISE it is read at halo points too, by the flow viscous residual. ---*/
      InitiateComms(geometry, config, MPI_QUANTITIES::STOCH_SOURCE_LANG);
      CompleteComms(geometry, config, MPI_QUANTITIES::STOCH_SOURCE_LANG);

      if (config->GetSBSParam().stochSourceType == ORNSTEIN_UHLENBECK) ComputeOU_Process(solver_container, config, geometry);
    }

  }

}

void CTurbSSTSolver::Postprocessing(CGeometry *geometry, CSolver **solver_container,
                                    CConfig *config, unsigned short iMesh) {
  SU2_ZONE_SCOPED

  const su2double a1 = constants[7];

  /*--- Compute turbulence gradients. ---*/

  if (config->GetKind_Gradient_Method() == GREEN_GAUSS) {
    SetSolution_Gradient_GG(geometry, config, -1);
  }
  if (config->GetKind_Gradient_Method() == WEIGHTED_LEAST_SQUARES) {
    SetSolution_Gradient_LS(geometry, config, -1);
  }

  AD::StartNoSharedReading();

  auto* flowNodes = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());

  SU2_OMP_FOR_STAT(omp_chunk_size)
  for (unsigned long iPoint = 0; iPoint < nPoint; iPoint++) {

    /*--- Compute blending functions and cross diffusion ---*/

    const su2double rho = flowNodes->GetDensity(iPoint);
    const su2double mu = flowNodes->GetLaminarViscosity(iPoint);

    const su2double dist = geometry->nodes->GetWall_Distance(iPoint);

    const su2double VorticityMag = max(GeometryToolbox::Norm(3, flowNodes->GetVorticity(iPoint)), 1e-12);
    const su2double StrainMag = max(flowNodes->GetStrainMag(iPoint), 1e-12);
    nodes->SetBlendingFunc(iPoint, mu, dist, rho, config->GetKind_Trans_Model());

    const su2double F2 = nodes->GetF2blending(iPoint);

    /*--- Compute the eddy viscosity ---*/

    const su2double kine = nodes->GetSolution(iPoint,0);
    const su2double omega = nodes->GetSolution(iPoint,1);

    const su2double eddy_visc_var = sstParsedOptions.version == SST_OPTIONS::V1994 ? VorticityMag : StrainMag;
    const su2double muT = max(0.0, rho * a1 * kine / max(a1 * omega, eddy_visc_var * F2));

    nodes->SetmuT(iPoint, muT);

  }
  END_SU2_OMP_FOR


  /*--- Compute turbulence index ---*/
  if (config->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE) {
    for (auto iMarker = 0; iMarker < config->GetnMarker_All(); iMarker++) {
      if (!config->GetViscous_Wall(iMarker)) continue;

      SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
      for (auto iVertex = 0u; iVertex < geometry->nVertex[iMarker]; iVertex++) {
        const auto iPoint = geometry->vertex[iMarker][iVertex]->GetNode();

        /*--- Check if the node belongs to the domain (i.e, not a halo node) ---*/

        if (!geometry->nodes->GetDomain(iPoint)) continue;

        const auto jPoint = geometry->vertex[iMarker][iVertex]->GetNormal_Neighbor();

        su2double shearStress = 0.0;
        for(auto iDim = 0u; iDim < nDim; iDim++) {
          shearStress += pow(solver_container[FLOW_SOL]->GetCSkinFriction(iMarker, iVertex, iDim), 2.0);
        }
        shearStress = sqrt(shearStress);

        const su2double FrictionVelocity = max(sqrt(shearStress/flowNodes->GetDensity(iPoint)), EPS);
        const su2double wall_dist = geometry->vertex[iMarker][iVertex]->GetNearestNeighborDistance();

        const su2double Derivative = flowNodes->GetLaminarViscosity(jPoint) * pow(nodes->GetSolution(jPoint, 0), 0.673) / wall_dist;
        const su2double turbulence_index = 6.1 * Derivative / pow(FrictionVelocity, 2.346);

        nodes->SetTurbIndex(iPoint, turbulence_index);
      }
      END_SU2_OMP_FOR
    }
  }

  AD::EndNoSharedReading();
}

void CTurbSSTSolver::Upwind_Residual(CGeometry* geometry, CSolver** solver_container, CNumerics**,
                                     CConfig* config, unsigned short iMesh) {
  SU2_ZONE_SCOPED

  const auto opt = ScalarFluxOptions::Interior(*config, config->GetBounded_Turb(),
                                               config->GetUse_Accurate_Turb_Jacobians());

  /*--- nVar is 2, or 5 with the three Langevin equations of stochastic backscatter. ---*/
  DispatchScheme<CScalarFlux_SST, 2, 5>(config, [&](auto tag) {
    EdgeFluxResidual<typename decltype(tag)::type>(geometry, solver_container, config, opt);
  });
}

void CTurbSSTSolver::BoundaryFlux(CGeometry* geometry, CSolver** solver_container, CConfig* config,
                                  const ScalarFluxOptions& opt, unsigned short val_marker) {
  DispatchScheme<CScalarFlux_SST, 2, 5>(config, [&](auto tag) {
    BoundaryFluxResidual<typename decltype(tag)::type>(geometry, solver_container, config, opt, val_marker);
  });
}

void CTurbSSTSolver::Source_Residual(CGeometry *geometry, CSolver **solver_container,
                                     CNumerics **numerics_container, CConfig *config, unsigned short iMesh) {
  SU2_ZONE_SCOPED

  bool axisymmetric = config->GetAxisymmetric();

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);
  const bool dualTime = (config->GetTime_Marching() == TIME_MARCHING::DT_STEPPING_1ST ||
                         config->GetTime_Marching() == TIME_MARCHING::DT_STEPPING_2ND);

  auto* flowNodes = su2staticcast_p<CFlowVariable*>(solver_container[FLOW_SOL]->GetNodes());

  /*--- Pick one numerics object per thread. ---*/
  auto* numerics = numerics_container[SOURCE_FIRST_TERM + omp_get_thread_num()*MAX_TERMS];

  /*--- Loop over all points. ---*/

  AD::StartNoSharedReading();

  SU2_OMP_FOR_DYN(omp_chunk_size)
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {

    /*--- Conservative variables w/o reconstruction ---*/

    numerics->SetPrimitive(flowNodes->GetPrimitive(iPoint), nullptr);

    /*--- Gradient of the primitive and conservative variables ---*/

    numerics->SetPrimVarGradient(flowNodes->GetGradient_Primitive(iPoint), nullptr);

    /*--- Turbulent variables w/o reconstruction, and its gradient ---*/

    numerics->SetScalarVar(nodes->GetSolution(iPoint), nullptr);
    numerics->SetScalarVarGradient(nodes->GetGradient(iPoint), nullptr);

    /*--- Set volume ---*/

    numerics->SetVolume(geometry->nodes->GetVolume(iPoint));

    /*--- Set distance to the surface ---*/

    numerics->SetDistance(geometry->nodes->GetWall_Distance(iPoint), 0.0);

    /*--- Menter's first blending function ---*/

    numerics->SetF1blending(nodes->GetF1blending(iPoint),0.0);

    /*--- Menter's second blending function ---*/

    numerics->SetF2blending(nodes->GetF2blending(iPoint));

    /*--- Set vorticity and strain rate magnitude ---*/

    numerics->SetVorticity(flowNodes->GetVorticity(iPoint), nullptr);

    numerics->SetStrainMag(flowNodes->GetStrainMag(iPoint), 0.0);

    /*--- Cross diffusion ---*/

    numerics->SetCrossDiff(nodes->GetCrossDiff(iPoint));

    /*--- Effective Intermittency ---*/
    if (config->GetKind_Trans_Model() == TURB_TRANS_MODEL::LM) {
      numerics->SetIntermittencyEff(solver_container[TRANS_SOL]->GetNodes()->GetIntermittencyEff(iPoint));
    }

    if (axisymmetric){
      /*--- Set y coordinate ---*/
      numerics->SetCoord(geometry->nodes->GetCoord(iPoint), geometry->nodes->GetCoord(iPoint));
    }

    if (config->GetKind_HybridRANSLES() != NO_HYBRIDRANSLES) {
      numerics->SetHybridLengthScale(nodes->GetDES_LengthScale(iPoint));

      /*--- FILTER_STRESSES correction of the k production. ---*/

      if (config->GetSBSParam().filterStresses) {
        numerics->SetLES_Mode(nodes->GetLES_Mode(iPoint), 0.0);
        for (unsigned short iVar = 0; iVar < 6; iVar++) {
          numerics->SetMeanStrainRate(iVar, flowNodes->GetMeanStrainRate(iPoint, iVar), 0.0);
        }
        /*--- Modeled fraction, only with the Stochastic Backscatter Model (1 otherwise). ---*/
        if (config->GetSBSParam().dampTimeFiltering && config->GetSBSParam().StochasticBackscatter) {
          numerics->SetModeledFraction(nodes->GetModeledFraction(iPoint), 0.0);
        }
      }

      /*--- Compute source terms in Langevin equations (Stochastic Basckscatter Model) ---*/

      if (config->GetSBSParam().StochasticBackscatter) {
        /*--- Modeled fraction for the stochastic source (SBS_DAMP_SOURCE). ---*/
        if (IsHybridRANSLES_SST(config->GetKind_HybridRANSLES()) && config->GetSBSParam().dampStochTerm) {
          numerics->SetModeledFraction(nodes->GetModeledFraction(iPoint), 0.0);
        }
        if (config->GetSBSParam().stochSourceType == LANGEVIN || config->GetSBSParam().stochSourceType == WHITE_NOISE) {
          for (unsigned short iDim = 0; iDim < nDim; iDim++)
            numerics->SetStochSource(nodes->GetLangevinSourceTerms(iPoint, iDim), iDim);
        } else {
          for (unsigned short iDim = 0; iDim < nDim; iDim++)
            numerics->SetStochSource(nodes->GetOU_Process(iPoint, iDim), iDim);
        }
        numerics->SetLES_Mode(nodes->GetLES_Mode(iPoint), 0.0);
        numerics->SetMaxDelta(nodes->GetDES_FilterWidth(iPoint), 0.0);
        /*--- Mean TKE, and k^n for the lagged Patankar sink (current k without dual time stepping). ---*/
        if (config->GetSBSParam().useMeanTurb) {
          numerics->SetAvgTurbKineticEnergy(nodes->GetMeanTurbKinEnergy(iPoint), 0.0);
          numerics->SetTurbVarTimeN(dualTime ? nodes->GetSolution_time_n(iPoint, 0) : nodes->GetSolution(iPoint, 0));
        }
      }
    }

    /*--- Compute the source term ---*/

    auto residual = numerics->ComputeResidual(config);

    /*--- Store the intermittency ---*/

    if (config->GetKind_Trans_Model() != TURB_TRANS_MODEL::NONE) {
      nodes->SetIntermittency(iPoint, numerics->GetIntermittencyEff());
    }

    /*--- Subtract residual and the Jacobian ---*/

    LinSysRes.SubtractBlock(iPoint, residual);
    if (implicit) Jacobian.SubtractBlock2Diag(iPoint, residual.jacobian_i);

  }
  END_SU2_OMP_FOR

  AD::EndNoSharedReading();

  /*--- Custom user defined source term (from the python wrapper) ---*/
  if (config->GetPyCustomSource()) {
    CustomSourceResidual(geometry, solver_container, numerics_container, config, iMesh);
  }

}

void CTurbSSTSolver::Source_Template(CGeometry *geometry, CSolver **solver_container, CNumerics *numerics,
                                     CConfig *config, unsigned short iMesh) {
  SU2_ZONE_SCOPED
}

void CTurbSSTSolver::BC_HeatFlux_Wall(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics,
                                      CNumerics *visc_numerics, CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);

  string Marker_Tag = config->GetMarker_All_TagBound(val_marker);
  WALL_TYPE WallType; su2double Roughness_Height;
  tie(WallType, Roughness_Height) = config->GetWallRoughnessProperties(Marker_Tag);
  const bool rough_wall = WallType == WALL_TYPE::ROUGH;

  /*--- Evaluate nu tilde at the closest point to the surface using the wall functions. ---*/

  if (config->GetWall_Functions()) {
    SU2_OMP_SAFE_GLOBAL_ACCESS(SetTurbVars_WF(geometry, solver_container, config, val_marker);)
    return;
  }

  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {

    const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();

    /*--- Check if the node belongs to the domain (i.e, not a halo node) ---*/
    if (!geometry->nodes->GetDomain(iPoint)) continue;

    /*--- distance to closest neighbor ---*/
    su2double wall_dist = geometry->vertex[val_marker][iVertex]->GetNearestNeighborDistance();

    /*--- Zero-initialized, so that the Langevin variables (if any) are zero at the wall. ---*/
    su2double solution[MAXNVAR] = {0.0};

    if (rough_wall) {
      /*--- Set wall values ---*/
      su2double density = solver_container[FLOW_SOL]->GetNodes()->GetDensity(iPoint);
      su2double laminar_viscosity = solver_container[FLOW_SOL]->GetNodes()->GetLaminarViscosity(iPoint);
      su2double WallShearStress = solver_container[FLOW_SOL]->GetWallShearStress(val_marker, iVertex);

      /*--- Compute non-dimensional velocity ---*/
      su2double FrictionVel = sqrt(fabs(WallShearStress)/density);

      /*--- Compute roughness in wall units. ---*/
      su2double kPlus = FrictionVel*Roughness_Height*density/laminar_viscosity;

      /*--- Modify the omega and k to account for a rough wall. ---*/

      switch (config->GetKindRoughSSTModel()) {
        /*--- Reference 1 original Wilcox (1998). ---*/
        case ROUGHSST_MODEL::WILCOX1998: {
          su2double S_R = 0.0;
          if (kPlus <= 25)
            S_R = pow(50/(kPlus+EPS), 2);
          else
            S_R = 100/(kPlus+EPS);

          solution[0] = 0.0;
          solution[1] = FrictionVel*FrictionVel*S_R/(laminar_viscosity/density);
        } break;
        /*--- Reference 2 from D.C. Wilcox Turbulence Modeling for CFD (2006) ---*/
        case ROUGHSST_MODEL::WILCOX2006: {
          su2double S_R = 0.0;
          if (kPlus <= 5)
            S_R = pow(200/(kPlus+EPS),2);
          else
            S_R = 100/(kPlus+EPS) + (pow(200/(kPlus+EPS),2) - 100/(kPlus+EPS))*exp(5-kPlus);

          solution[0] = 0.0;
          solution[1] = FrictionVel*FrictionVel*S_R/(laminar_viscosity/density);
        } break;
        /*--- Knopp eddy viscosity limiter ---*/
        case ROUGHSST_MODEL::LIMITER_KNOPP: {
          su2double d0 = 0.03*Roughness_Height*min(1.0, pow((kPlus + EPS )/30.0, 2.0/3.0))*min(1.0, pow((kPlus + EPS)/45.0, 0.25))*min(1.0, pow((kPlus + EPS) /60, 0.25));
          solution[0] = (FrictionVel*FrictionVel / sqrt(constants[6]))*min(1.0, kPlus / 90.0);

          const su2double kappa = config->GetwallModel_Kappa();
          su2double beta_1 = constants[4];
          solution[1] = min( FrictionVel/(sqrt(constants[6])*d0*kappa), 60.0*laminar_viscosity/(density*beta_1*pow(wall_dist,2)));
        } break;
        /*--- Aupoix eddy viscosity limiter ---*/
        case (ROUGHSST_MODEL::LIMITER_AUPOIX): {
          su2double k0Plus = ( 1.0 /sqrt( constants[6])) * tanh((log10((kPlus +EPS ) / 30.0) + 1.0 - 1.0*tanh( (kPlus + EPS) / 125.0))*tanh((kPlus + EPS) / 125.0));
          su2double kwallPlus = max(0.0, k0Plus);
          su2double kwall = kwallPlus*FrictionVel*FrictionVel;

          su2double omegawallPlus = (300.0 / pow(kPlus + EPS, 2.0)) * pow(tanh(15.0 / (4.0*kPlus)), -1.0) + (191.0 / (kPlus + EPS))*(1.0 - exp(-kPlus / 250.0));

          solution[0] = kwall;
          solution[1] = omegawallPlus*FrictionVel*FrictionVel*density/laminar_viscosity;
        } break;
      }
    } else { // smooth wall
      /*--- Set wall values ---*/
      su2double density = solver_container[FLOW_SOL]->GetNodes()->GetDensity(iPoint);
      su2double laminar_viscosity = solver_container[FLOW_SOL]->GetNodes()->GetLaminarViscosity(iPoint);

      su2double beta_1 = constants[4];
      solution[0] = 0.0;
      solution[1] = 60.0*laminar_viscosity/(density*beta_1*pow(wall_dist,2));
    }

    /*--- Set the solution values and zero the residual ---*/
    nodes->SetSolution_Old(iPoint, solution);
    nodes->SetSolution(iPoint, solution);
    LinSysRes.SetBlock_Zero(iPoint);

    if (implicit) {
      /*--- Change rows of the Jacobian (includes 1 in the diagonal), Langevin variables included. ---*/
      for (auto iVar = 0u; iVar < nVar; iVar++)
        Jacobian.DeleteValsRowi(iPoint, iVar);
    }
  }
  END_SU2_OMP_FOR
}


void CTurbSSTSolver::SetTurbVars_WF(CGeometry *geometry, CSolver **solver_container,
                                    const CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  const bool implicit = (config->GetKind_TimeIntScheme() == EULER_IMPLICIT);

  /*--- von Karman constant from boundary layer theory ---*/
  const su2double kappa = config->GetwallModel_Kappa();
  const su2double minYPlus = config->GetwallModel_MinYPlus();
  /*--- relaxation factor for k-omega values ---*/
  const su2double relax = config->GetwallModel_RelFac();

  /*--- Loop over all of the vertices on this boundary marker ---*/

  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {

    const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();
    const auto iPoint_Neighbor = geometry->vertex[val_marker][iVertex]->GetNormal_Neighbor();
    if (!geometry->nodes->GetDomain(iPoint_Neighbor)) continue;

    su2double Y_Plus = solver_container[FLOW_SOL]->GetYPlus(val_marker, iVertex);
    su2double Lam_Visc_Wall = solver_container[FLOW_SOL]->GetNodes()->GetLaminarViscosity(iPoint);

    /*--- Do not use wall model at the ipoint when y+ < "limit", use zero flux (Neumann) conditions. ---*/

    if (Y_Plus < minYPlus) {
      /* --- Use zero flux (Neumann) conditions, i.e. nothing has to be done. --- */
      continue;
    }

    su2double Eddy_Visc = solver_container[FLOW_SOL]->GetEddyViscWall(val_marker, iVertex);
    su2double k = nodes->GetSolution(iPoint_Neighbor,0);
    su2double omega = nodes->GetSolution(iPoint_Neighbor,1);
    su2double Density_Wall = solver_container[FLOW_SOL]->GetNodes()->GetDensity(iPoint);
    su2double U_Tau = solver_container[FLOW_SOL]->GetUTau(val_marker, iVertex);
    su2double y = Y_Plus*Lam_Visc_Wall/(Density_Wall*U_Tau);

    su2double omega1 = 6.0*Lam_Visc_Wall/(0.075*Density_Wall*y*y);  // eq. 19
    su2double omega0 = U_Tau/(sqrt(0.09)*kappa*y);                  // eq. 20
    su2double omega_new = sqrt(omega0*omega0 + omega1*omega1);      // eq. 21 Nichols & Nelson
    su2double k_new = omega_new * Eddy_Visc/Density_Wall;           // eq. 22 Nichols & Nelson
                                           // (is this the correct density? paper says rho and not rho_w)

    /*--- put some relaxation factor on the k-omega values ---*/
    k += relax*(k_new - k);
    omega += relax*(omega_new - omega);

    su2double solution[MAXNVAR] = {k, omega};

    nodes->SetSolution_Old(iPoint_Neighbor,solution);
    nodes->SetSolution(iPoint_Neighbor,solution);

    LinSysRes.SetBlock_Zero(iPoint_Neighbor);

    if (implicit) {
      /*--- includes 1 in the diagonal ---*/
      Jacobian.DeleteValsRowi(iPoint_Neighbor, 0);
      Jacobian.DeleteValsRowi(iPoint_Neighbor, 1);
    }
  }
}

void CTurbSSTSolver::SetDES_LengthScale(CSolver **solver, CGeometry *geometry, CConfig *config){
  SU2_ZONE_SCOPED

  const auto kind_hybridRANSLES = config->GetKind_HybridRANSLES();

  auto* flowNodes = su2staticcast_p<CFlowVariable*>(solver[FLOW_SOL]->GetNodes());

  const su2double C_DES1 = config->GetConst_DES_1();
  const su2double C_DES2 = config->GetConst_DES_2();
  const su2double LES_FilterWidth = config->GetLES_FilterWidth();
  const bool enforceLES = config->GetEnforceLES();

  /*--- Work space of the EDDES length scale, private to each thread and reused for all its points. ---*/
  ShearLayerWorkspace slaWorkspace;

  SU2_OMP_FOR_DYN(omp_chunk_size)
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++){

    const su2double StrainMag = max(flowNodes->GetStrainMag(iPoint), 1e-12);
    const auto Vorticity      = flowNodes->GetVorticity(iPoint);
    const su2double VortMag   = max(GeometryToolbox::Norm(3, Vorticity), 1e-12);

    const su2double kappa2 = 0.41*0.41;
    const su2double wallDist2 = geometry->nodes->GetWall_Distance(iPoint)*geometry->nodes->GetWall_Distance(iPoint);
    /*--- kappa^2 d^2 sqrt(U_ij U_ij), the denominator of r_d. ---*/
    const su2double rdDenom = max(kappa2*wallDist2 * sqrt(0.5 * (StrainMag*StrainMag + VortMag*VortMag)), 1e-10);

    const su2double eddyVisc = nodes->GetmuT(iPoint)/flowNodes->GetDensity(iPoint);
    const su2double lamVisc = flowNodes->GetLaminarViscosity(iPoint)/flowNodes->GetDensity(iPoint);

    /*--- User-specified LES_FILTER_WIDTH replaces the grid-based filter width of every model. ---*/
    const su2double h_max = (LES_FilterWidth > 0.0) ? LES_FilterWidth : geometry->nodes->GetMaxLength(iPoint);
    su2double h_wn = 0.0;
    if (kind_hybridRANSLES == SST_IDDES || kind_hybridRANSLES == SST_SIDDES) {
      const auto normal = geometry->nodes->GetWallNormal(iPoint);
      if (normal != nullptr) {
        const auto coord = geometry->nodes->GetCoord(iPoint);
        for (const auto neighbor : geometry->nodes->GetPoints(iPoint)) {
          const auto neighborCoord = geometry->nodes->GetCoord(neighbor);
          h_wn = max(h_wn, GeometryToolbox::WallNormalEdgeLength(nDim, coord, neighborCoord, normal));
        }
      }
    }
    const su2double C_DES = C_DES1 * nodes->GetF1blending(iPoint) + C_DES2 * (1-nodes->GetF1blending(iPoint));
    const su2double l_RANS = max(sqrt(max(nodes->GetSolution(iPoint, 0), 0.0)) /
                                 max(constants[6] * nodes->GetSolution(iPoint, 1), 1e-10), 1e-10);

    su2double DES_lengthScale = 0.0;

    /*--- LES filter width Delta of the model (also used by the Stochastic Backscatter Model). ---*/
    su2double Delta = h_max;

    /*--- DDES uses f_d only when the LES length is shorter. IDDES always blends the two lengths, so its
     LES weight is 1-ftilda_d even when the LES length exceeds the RANS length. ---*/
    su2double lesSensor = 0.0;

    switch(kind_hybridRANSLES){
      case SST_DES: {
        /*--- DES97, SST counterpart of SA_DES (Strelets 2001). ---*/

        const su2double l_LES = C_DES * Delta;
        DES_lengthScale = min(l_RANS, l_LES);
        if (l_RANS > l_LES) lesSensor = 1.0;

        break;
      }
      /*--- SST DDES and IDDES follow Gritskevich et al. (DOI:10.1007/s10494-011-9378-4). ---*/
      case SST_DDES: {

        const su2double r_d = (eddyVisc + lamVisc) / rdDenom;
        const su2double C_d1 = 20.0;
        const su2double C_d2 = 3.0;

        const su2double f_d = 1 - tanh(pow(C_d1 * r_d, C_d2));

        const su2double l_LES = C_DES * Delta;

        /*--- = l_RANS - f_d max(0, l_RANS - l_LES), without the cancellation when l_RANS >> l_LES. ---*/
        DES_lengthScale = (l_RANS <= l_LES) ? su2double(l_RANS) : su2double((1.0 - f_d)*l_RANS + f_d*l_LES);
        if (l_RANS > l_LES) lesSensor = f_d;

        break;
      }
      case SST_ZDES: {
        /*--- DDES with the vorticity-based subgrid length-scale of Deck (Theor. Comput. Fluid Dyn. 26, 2012). ---*/

        const su2double r_d = (eddyVisc + lamVisc) / rdDenom;
        const su2double f_d = 1 - tanh(pow(20.0 * r_d, 3.0));

        /*--- The vorticity-based filter width is undefined without vorticity, and only used in the LES region. ---*/
        const su2double omegaNorm = GeometryToolbox::Norm(3, Vorticity);
        if (LES_FilterWidth <= 0.0 && f_d >= 0.99 && omegaNorm > EPS) {
          const auto coord_i = geometry->nodes->GetCoord(iPoint);
          su2double delta[MAXNDIM] = {}, ratioOmega[MAXNDIM] = {};
          for (const auto jPoint : geometry->nodes->GetPoints(iPoint)) {
            const auto coord_j = geometry->nodes->GetCoord(jPoint);
            for (auto iDim = 0u; iDim < nDim; iDim++)
              delta[iDim] = max(delta[iDim], fabs(coord_j[iDim] - coord_i[iDim]));
          }
          for (auto iDim = 0u; iDim < 3; iDim++) ratioOmega[iDim] = Vorticity[iDim]/omegaNorm;

          Delta = sqrt(pow(ratioOmega[0], 2)*delta[1]*delta[2] +
                       pow(ratioOmega[1], 2)*delta[0]*delta[2] +
                       pow(ratioOmega[2], 2)*delta[0]*delta[1]);
        }

        const su2double l_LES = C_DES * Delta;
        /*--- = l_RANS - f_d max(0, l_RANS - l_LES), without the cancellation when l_RANS >> l_LES. ---*/
        DES_lengthScale = (l_RANS <= l_LES) ? su2double(l_RANS) : su2double((1.0 - f_d)*l_RANS + f_d*l_LES);
        if (l_RANS > l_LES) lesSensor = f_d;

        break;
      }
      case SST_IDDES: {

        // Constants
        const su2double C_w = 0.15;
        const su2double C_dt1 = 20.0;
        const su2double C_dt2 = 3.0;
        const su2double C_l = 5.0;
        const su2double C_t = 1.87;

        const su2double alpha = 0.25 - sqrt(wallDist2) / h_max;
        const su2double f_b = min(2.0 * exp(-9.0 * alpha*alpha), 1.0);
        const su2double r_dt = eddyVisc / rdDenom;
        const su2double f_dt = 1 - tanh(pow(C_dt1 * r_dt, C_dt2));
        const su2double ftilda_d = max(1.0 - f_dt, f_b);

        const su2double r_dl = lamVisc / rdDenom;
        const su2double f_l = tanh(pow(C_l*C_l*r_dl, 10.0));
        const su2double f_t = tanh(pow(C_t*C_t*r_dt, 3.0));
        const su2double f_e2 = 1.0 - max(f_t, f_l);
        const su2double f_e1 = alpha >= 0.0 ? 2.0 * exp(-11.09*alpha*alpha) : 2.0 * exp(-9.0*alpha*alpha);
        const su2double f_e = f_e2 * max((f_e1 - 1.0), 0.0);

        Delta = min(max(C_w * max(sqrt(wallDist2), h_max), h_wn), h_max);
        const su2double l_LES = C_DES * Delta;

        DES_lengthScale = ftilda_d *(1.0+f_e)*l_RANS + (1.0 - ftilda_d) * l_LES;
        lesSensor = 1.0 - ftilda_d;

        break;
      }
      case SST_SIDDES: {
        /*--- Simplified IDDES of Gritskevich et al. (Section 5 and Eq. 12): IDDES without the elevating
         function f_e. ---*/

        // Constants
        const su2double C_w = 0.15;
        const su2double C_dt1 = 20.0;
        const su2double C_dt2 = 3.0;

        const su2double alpha = 0.25 - sqrt(wallDist2) / h_max;
        const su2double f_b = min(2.0 * exp(-9.0 * alpha*alpha), 1.0);
        const su2double r_dt = eddyVisc / rdDenom;
        const su2double f_dt = 1 - tanh(pow(C_dt1 * r_dt, C_dt2));
        const su2double ftilda_d = max(1.0 - f_dt, f_b);

        Delta = min(max(C_w * max(sqrt(wallDist2), h_max), h_wn), h_max);
        const su2double l_LES = C_DES * Delta;

        DES_lengthScale = ftilda_d*l_RANS + (1.0 - ftilda_d) * l_LES;
        lesSensor = 1.0 - ftilda_d;

        break;
      }
      case SST_EDDES: {
        /*--- DDES with the shear-layer-adapted subgrid length-scale of Shur et al. (An Enhanced Version of DES with
         Rapid Transition from RANS to LES in Separated Flows, Flow Turbulence Combust 95, 2015), applied to the SST model
         as in Guseva et al. (Flow Turbulence Combust 98, 2017) and Xiao et al. (Int. J. Heat Fluid Flow 85, 2020). ---*/

        const su2double r_d = (eddyVisc + lamVisc) / rdDenom;
        const su2double C_d1 = 20.0;
        const su2double C_d2 = 3.0;

        const su2double f_d = 1 - tanh(pow(C_d1 * r_d, C_d2));

        if (LES_FilterWidth <= 0.0)
          Delta = ShearLayerAdaptedLengthScale(geometry, iPoint, Vorticity, f_d < 0.99, slaWorkspace);

        const su2double l_LES = C_DES * Delta;
        /*--- = l_RANS - f_d max(0, l_RANS - l_LES), without the cancellation when l_RANS >> l_LES. ---*/
        DES_lengthScale = (l_RANS <= l_LES) ? su2double(l_RANS) : su2double((1.0 - f_d)*l_RANS + f_d*l_LES);
        if (l_RANS > l_LES) lesSensor = f_d;

        break;
      }
    }

    if (enforceLES) {
      DES_lengthScale = C_DES * Delta;
      lesSensor = 1.0;
    }

    nodes->SetDES_LengthScale(iPoint, max(DES_lengthScale, 1e-10));
    nodes->SetLES_Mode(iPoint, lesSensor);
    nodes->SetDES_FilterWidth(iPoint, Delta);

  }
  END_SU2_OMP_FOR
}

void CTurbSSTSolver::SetBackscatterInBox(CConfig *config, CGeometry *geometry) {
  SU2_ZONE_SCOPED

  auto sbsBoxBounds = config->GetSBSParam().StochBackscatterBoxBounds;

  SU2_OMP_FOR_STAT(omp_chunk_size)
  for (unsigned long iPoint = 0; iPoint < nPoint; iPoint++) {
    const auto coord = geometry->nodes->GetCoord(iPoint);
    bool outOfBoxX = (coord[0]<sbsBoxBounds[0] || coord[0]>sbsBoxBounds[1]);
    bool outOfBoxY = (coord[1]<sbsBoxBounds[2] || coord[1]>sbsBoxBounds[3]);
    bool outOfBoxZ = (coord[2]<sbsBoxBounds[4] || coord[2]>sbsBoxBounds[5]);
    bool outOfBox  = (outOfBoxX || outOfBoxY || outOfBoxZ);
    su2double sbsInBox = outOfBox ? 0.0 : 1.0;
    nodes->SetSBSInBox(iPoint, sbsInBox);
  }
  END_SU2_OMP_FOR

}

void CTurbSSTSolver::SetLangevinSourceTerms(CConfig *config, CGeometry* geometry) {
  SU2_ZONE_SCOPED

  const su2double dummySource = 1e3;
  unsigned long timeIter = config->GetTimeIter();

  /*--- Unit-variance noise where the LES sensor (which weights the forcing) is not negligible. ---*/
  const su2double minLesSensor = 1e-5;

  SU2_OMP_FOR_STAT(omp_chunk_size)
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++){
    unsigned long iPointGlobal = geometry->nodes->GetGlobalIndex(iPoint);
    for (unsigned short iDim = 0; iDim < nDim; iDim++){
      su2double lesSensor = nodes->GetLES_Mode(iPoint) * nodes->GetSBSInBox(iPoint);
      if (lesSensor > minLesSensor) {
        su2double rnd = RandomToolbox::GetNormal(iPointGlobal, iDim, timeIter);
        nodes->SetLangevinSourceTermsOld(iPoint, iDim, rnd);
        nodes->SetLangevinSourceTerms(iPoint, iDim, rnd);
      } else {
        nodes->SetLangevinSourceTermsOld(iPoint, iDim, dummySource);
        nodes->SetLangevinSourceTerms(iPoint, iDim, 0.0);
      }
    }
  }
  END_SU2_OMP_FOR

  for (unsigned short iMarker = 0; iMarker < config->GetnMarker_All(); iMarker++) {
    SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
    for (unsigned long iVertex = 0; iVertex < geometry->nVertex[iMarker]; iVertex++) {
      unsigned long iPoint = geometry->vertex[iMarker][iVertex]->GetNode();
      const auto kindBC = config->GetMarker_All_KindBC(iMarker);
      if (kindBC != SEND_RECEIVE && kindBC != PERIODIC_BOUNDARY) {
        for (unsigned short iDim = 0; iDim < nDim; iDim++) {
          nodes->SetLangevinSourceTermsOld(iPoint, iDim, dummySource);
          nodes->SetLangevinSourceTerms(iPoint, iDim, 0.0);
        }
      }
    }
    END_SU2_OMP_FOR
  }

  /*--- Copy the noise (and the active flag) to the passive periodic face. ---*/

  if (config->GetnMarker_Periodic() > 0) {
    SU2_OMP_FOR_STAT(omp_chunk_size)
    for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
      for (unsigned short iDim = 0; iDim < nDim; iDim++) {
        nodes->SetSBSPeriodicBuf(iPoint, iDim, nodes->GetLangevinSourceTermsOld(iPoint, iDim));
        nodes->SetSBSPeriodicBuf(iPoint, 3+iDim, nodes->GetLangevinSourceTerms(iPoint, iDim));
      }
    }
    END_SU2_OMP_FOR

    SBSPeriodicComm(geometry, config, PERIODIC_SBS_COPY);

    SU2_OMP_FOR_STAT(omp_chunk_size)
    for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
      for (unsigned short iDim = 0; iDim < nDim; iDim++) {
        nodes->SetLangevinSourceTermsOld(iPoint, iDim, nodes->GetSBSPeriodicBuf(iPoint, iDim));
        nodes->SetLangevinSourceTerms(iPoint, iDim, nodes->GetSBSPeriodicBuf(iPoint, 3+iDim));
      }
    }
    END_SU2_OMP_FOR
  }
}

su2double CTurbSSTSolver::GetStochTimeScale(const CGeometry*, CSolver**, const CConfig* config,
                                            unsigned long iPoint) const {
  const su2double timeStep = config->GetDelta_UnstTimeND();
  const su2double tke = config->GetSBSParam().useMeanTurb ? nodes->GetMeanTurbKinEnergy(iPoint) : nodes->GetSolution(iPoint, 0);
  const su2double timeLES = config->GetSBSParam().SBS_Ctau * nodes->GetDES_FilterWidth(iPoint) / sqrt(max(tke, 1e-10));
  const su2double timeRANS = 1.0 / (constants[6] * max(nodes->GetSolution(iPoint, 1), 1e-10));
  const su2double lesMode = nodes->GetLES_Mode(iPoint);
  return min(timeRANS, 10.0*timeStep) * (1.0-lesMode) + timeLES * lesMode;
}

void CTurbSSTSolver::ComputeOU_Process(CSolver **solver, CConfig *config, CGeometry *geometry) {
  SU2_ZONE_SCOPED

  su2double timeStep = config->GetDelta_UnstTimeND();

  SU2_OMP_FOR_STAT(omp_chunk_size)
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
    su2double timeRatio = timeStep / GetStochTimeScale(geometry, solver, config, iPoint);
    su2double term1 = exp(-timeRatio);
    su2double term2 = (timeRatio < 1e-6) ? sqrt(2.0*timeRatio) : sqrt(1.0-exp(-2.0*timeRatio));
    for (unsigned short iDim = 0; iDim < nDim; iDim++) {
      su2double stochSourceOld = nodes->GetOU_Process(iPoint, iDim);
      su2double langevinSource = nodes->GetLangevinSourceTerms(iPoint, iDim);
      su2double stochSourceNew = stochSourceOld*term1 + term2*langevinSource;
      nodes->SetOU_Process(iPoint, iDim, stochSourceNew);
    }
  }
  END_SU2_OMP_FOR

  /*--- Keep both copies of a periodic point identical. ---*/

  if (config->GetnMarker_Periodic() > 0) {
    SU2_OMP_FOR_STAT(omp_chunk_size)
    for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++)
      for (unsigned short iDim = 0; iDim < nDim; iDim++)
        nodes->SetSBSPeriodicBuf(iPoint, iDim, nodes->GetOU_Process(iPoint, iDim));
    END_SU2_OMP_FOR

    SBSPeriodicComm(geometry, config, PERIODIC_SBS_COPY);

    SU2_OMP_FOR_STAT(omp_chunk_size)
    for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++)
      for (unsigned short iDim = 0; iDim < nDim; iDim++)
        nodes->SetOU_Process(iPoint, iDim, nodes->GetSBSPeriodicBuf(iPoint, iDim));
    END_SU2_OMP_FOR
  }

  InitiateComms(geometry, config, MPI_QUANTITIES::OU_PROCESS);
  CompleteComms(geometry, config, MPI_QUANTITIES::OU_PROCESS);
}

void CTurbSSTSolver::SmoothLangevinSourceTerms(CConfig* config, CGeometry* geometry) {
  SU2_ZONE_SCOPED

  static std::array<su2double, 3> globalResNorm;
  static std::array<unsigned long, 3> global_nPointLES;
  static std::array<su2double, 6> globalChecks;
  /*--- Static, so that all OpenMP threads see the same control-flow scalars. ---*/
  static std::array<su2double, 3> globalRho, globalRhoPrev, globalAlpha, globalOmega, globalR0V, globalTS, globalTT;

  const su2double cDelta = config->GetSBSParam().SBS_Cdelta;
  const unsigned short maxIter = config->GetSBSParam().SBS_maxIterSmooth;
  const su2double tol = -5.0;
  const su2double sourceLim = 5.0;
  const su2double eps_breakdown = 1e-50;
  /*--- Refresh interval of the non-orthogonal correction (RHS), each refresh restarts BiCGSTAB. ---*/
  const unsigned short gradRefreshInterval = 5;
  unsigned long timeIter = config->GetTimeIter();
  unsigned long restartIter = config->GetRestart_Iter();

  /*--- Assemble the system matrix (geometric), sums completed at periodic points. ---*/

  if (timeIter == restartIter) {
    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
      su2double maxDelta = nodes->GetDES_FilterWidth(iPoint);
      su2double b2 = cDelta * maxDelta * maxDelta;
      su2double volume_iPoint = geometry->nodes->GetVolume(iPoint) + geometry->nodes->GetPeriodicVolume(iPoint);
      auto coord_i = geometry->nodes->GetCoord(iPoint);
      const auto nNeighbors = geometry->nodes->GetnPoint(iPoint);

      /*--- smoothMatrix/smoothBetaVec (see CTurbSSTVariable) are fixed-size, MAXNNEIGHBORS wide;
            silently exceeding that bound here would overrun those buffers. ---*/
      if (nNeighbors > CTurbSSTVariable::MAXNNEIGHBORS) {
        SU2_MPI::Error("Point " + std::to_string(iPoint) + " has " + std::to_string(nNeighbors) +
                       " point-to-point neighbors, exceeding CTurbSSTVariable::MAXNNEIGHBORS (" +
                       std::to_string(CTurbSSTVariable::MAXNNEIGHBORS) + "). Increase MAXNNEIGHBORS "
                       "in CTurbSSTVariable.hpp and recompile.", CURRENT_FUNCTION);
      }

      su2double sumA = 0.0;
      su2double betaTensor[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // xx, yy, zz, xy, yz, xz
      for (unsigned short iNode = 0; iNode < nNeighbors; iNode++) {
        auto jPoint = geometry->nodes->GetPoint(iPoint, iNode);
        auto coord_j = geometry->nodes->GetCoord(jPoint);
        auto iEdge = geometry->nodes->GetEdge(iPoint, iNode);
        auto* normal = geometry->edges->GetNormal(iEdge);
        su2double area = GeometryToolbox::Norm(nDim, normal);
        su2double dx_ij_vec[3];
        for (unsigned short index = 0; index < nDim; index++)
          dx_ij_vec[index] = coord_j[index] - coord_i[index];
        su2double distance = GeometryToolbox::Norm(nDim, dx_ij_vec);
        su2double dist_ij_2 = max(distance*distance, 1e-10);
        su2double dot_nd = 0.0;
        for (unsigned short index = 0; index < nDim; index++)
          dot_nd += normal[index] * dx_ij_vec[index];
        su2double sign = (geometry->edges->GetNode(iEdge, 0) == iPoint) ? 1.0 : -1.0;
        su2double d_normal = sign * dot_nd / max(area*distance, 1e-10);
        su2double a_ij = area/volume_iPoint * fabs(d_normal) * b2/max(distance, 1e-10);
        nodes->SetSmoothingMatrixCoeff(iPoint, iNode, a_ij);
        sumA += a_ij;

        /*--- Directional coefficients of the operator, for the Bessel scaling. ---*/

        const su2double halfA = 0.5 * a_ij / dist_ij_2;
        betaTensor[0] += halfA * dx_ij_vec[0] * dx_ij_vec[0];
        betaTensor[1] += halfA * dx_ij_vec[1] * dx_ij_vec[1];
        betaTensor[2] += halfA * dx_ij_vec[2] * dx_ij_vec[2];
        betaTensor[3] += halfA * dx_ij_vec[0] * dx_ij_vec[1];
        betaTensor[4] += halfA * dx_ij_vec[1] * dx_ij_vec[2];
        betaTensor[5] += halfA * dx_ij_vec[0] * dx_ij_vec[2];

        /*--- betaVec = (b2/V_i) * sign * (normal - (dot_nd/dist_ij_2)*edge_vector), the coefficient
              such that mean_grad_face . betaVec gives the non-orthogonal (tangential) part of the
              gradient-based diffusive flux, consistent with CAvgGrad_Base::CorrectGradient. ---*/

        for (unsigned short index = 0; index < nDim; index++) {
          su2double betaVec = (b2/volume_iPoint) * sign * (normal[index] - (dot_nd/dist_ij_2) * dx_ij_vec[index]);
          nodes->SetSmoothingBetaVec(iPoint, iNode, index, betaVec);
        }
      }
      nodes->SetSBSPeriodicBuf(iPoint, 0, sumA);
      for (unsigned short iComp = 0; iComp < 6; iComp++)
        nodes->SetSBSPeriodicBuf(iPoint, 1+iComp, betaTensor[iComp]);
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    SBSPeriodicComm(geometry, config, PERIODIC_SBS_SUM);

    /*--- Diagonal coefficient and Bessel integral (geometric, computed once). ---*/

    SU2_OMP_FOR_DYN(omp_chunk_size)
    for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
      nodes->SetSmoothingDiag(iPoint, 1.0 + nodes->GetSBSPeriodicBuf(iPoint, 0));

      if (!config->GetSBSParam().besselScaleFactor) continue;

      /*--- Eigenvalues (beta_I, beta_J, beta_K) of the symmetric 3x3 tensor betaTensor. ---*/

      su2double M[3][3];
      M[0][0] = nodes->GetSBSPeriodicBuf(iPoint, 1);
      M[1][1] = nodes->GetSBSPeriodicBuf(iPoint, 2);
      M[2][2] = nodes->GetSBSPeriodicBuf(iPoint, 3);
      M[0][1] = M[1][0] = nodes->GetSBSPeriodicBuf(iPoint, 4);
      M[1][2] = M[2][1] = nodes->GetSBSPeriodicBuf(iPoint, 5);
      M[0][2] = M[2][0] = nodes->GetSBSPeriodicBuf(iPoint, 6);

      su2double lambda[3] = {0.0};
      const su2double p1 = M[0][1]*M[0][1] + M[1][2]*M[1][2] + M[0][2]*M[0][2];
      if (p1 < 1e-20) {
        lambda[0] = M[0][0];
        lambda[1] = M[1][1];
        lambda[2] = M[2][2];
      } else {
        const su2double trace = (M[0][0] + M[1][1] + M[2][2]) / 3.0;
        const su2double p2 = pow(M[0][0]-trace, 2) + pow(M[1][1]-trace, 2) + pow(M[2][2]-trace, 2) + 2.0 * p1;
        const su2double p = sqrt(p2 / 6.0);
        su2double B[3][3];
        for (unsigned short ind1 = 0; ind1 < 3; ind1++)
          for (unsigned short ind2 = 0; ind2 < 3; ind2++)
            B[ind1][ind2] = (M[ind1][ind2] - ((ind1 == ind2) ? trace : 0.0)) / p;
        const su2double detB =
            B[0][0]*(B[1][1]*B[2][2] - B[1][2]*B[2][1]) -
            B[0][1]*(B[1][0]*B[2][2] - B[1][2]*B[2][0]) +
            B[0][2]*(B[1][0]*B[2][1] - B[1][1]*B[2][0]);
        const su2double r = max(min(0.5 * detB, 1.0), -1.0);
        const su2double phi = acos(r) / 3.0;
        lambda[0] = trace + 2.0*p*cos(phi);
        lambda[1] = trace + 2.0*p*cos(phi + 2.0*PI_NUMBER/3.0);
        lambda[2] = trace + 2.0*p*cos(phi + 4.0*PI_NUMBER/3.0);
      }
      for (unsigned short iComp = 0; iComp < 3; iComp++) lambda[iComp] = max(lambda[iComp], 0.0);

      nodes->SetBesselIntegral(iPoint, RandomToolbox::GetBesselIntegral(lambda[0], lambda[1], lambda[2]));
    }
    END_SU2_OMP_FOR
  }

  /*--- Active points, and points read by them (gradient, phat/shat). Master thread only. ---*/

  using WorkVecs = std::array<std::vector<su2double>, 3>;
  std::array<std::vector<unsigned long>, 3> activePoints, gradPoints;
  std::array<std::vector<bool>, 3> isActive;
  std::vector<bool> isPeriodic;
  WorkVecs bRhs, rVec, rhat0Vec, pVec, vVec, sVec, tVec;

  BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
    isPeriodic.assign(nPointDomain, false);
    for (unsigned short iMarker = 0; iMarker < config->GetnMarker_All(); iMarker++) {
      if (config->GetMarker_All_KindBC(iMarker) != PERIODIC_BOUNDARY) continue;
      for (unsigned long iVertex = 0; iVertex < geometry->nVertex[iMarker]; iVertex++) {
        const auto iPoint = geometry->vertex[iMarker][iVertex]->GetNode();
        if (iPoint < nPointDomain) isPeriodic[iPoint] = true;
      }
    }

    unsigned long local_nPointLES[3] = {0, 0, 0};
    for (unsigned short iDim = 0; iDim < nDim; iDim++) {
      isActive[iDim].assign(nPointDomain, false);
      for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
        if (nodes->GetLangevinSourceTermsOld(iPoint, iDim) > 3.0*sourceLim) continue;
        isActive[iDim][iPoint] = true;
        activePoints[iDim].push_back(iPoint);
      }
      /*--- Halo neighbors may be active, periodic points need their partial gradient. ---*/
      for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
        bool needed = isActive[iDim][iPoint] || isPeriodic[iPoint];
        for (unsigned short iNode = 0; !needed && iNode < geometry->nodes->GetnPoint(iPoint); iNode++) {
          const auto jPoint = geometry->nodes->GetPoint(iPoint, iNode);
          needed = (jPoint >= nPointDomain) || isActive[iDim][jPoint];
        }
        if (needed) gradPoints[iDim].push_back(iPoint);
      }
      for (auto* vec : {&bRhs, &rVec, &rhat0Vec, &pVec, &vVec, &sVec, &tVec}) (*vec)[iDim].assign(activePoints[iDim].size(), 0.0);
      local_nPointLES[iDim] = activePoints[iDim].size();
    }
    SU2_MPI::Allreduce(local_nPointLES, global_nPointLES.data(), nDim, MPI_UNSIGNED_LONG, MPI_SUM, SU2_MPI::GetComm());
  }
  END_SU2_OMP_SAFE_GLOBAL_ACCESS

  /*--- Matrix-free A(x)_i = diag_i*x_i - sum_j(a_ij*x_j), for all the components in comps. ---*/

  auto ComputeMatVec = [&](const std::vector<unsigned short>& comps, auto&& GetInput, WorkVecs& out) {
    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (const auto iDim : comps) {
      for (const auto iPoint : activePoints[iDim]) {
        su2double sum = 0.0;
        for (unsigned short iNode = 0; iNode < geometry->nodes->GetnPoint(iPoint); iNode++) {
          auto jPoint = geometry->nodes->GetPoint(iPoint, iNode);
          su2double a_ij = nodes->GetSmoothingMatrixCoeff(iPoint, iNode);
          sum += a_ij * GetInput(jPoint, iDim);
        }
        nodes->SetSBSPeriodicBuf(iPoint, iDim, sum);
      }
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    SBSPeriodicComm(geometry, config, PERIODIC_SBS_SUM);

    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (const auto iDim : comps) {
      for (unsigned long k = 0; k < activePoints[iDim].size(); k++) {
        const auto iPoint = activePoints[iDim][k];
        out[iDim][k] = nodes->GetSmoothingDiag(iPoint)*GetInput(iPoint, iDim) - nodes->GetSBSPeriodicBuf(iPoint, iDim);
      }
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS
  };

  /*--- Dot products over the active points, a single Allreduce for all components and jobs. ---*/

  struct DotJob { const WorkVecs* a; const WorkVecs* b; std::array<su2double, 3>* out; };

  auto DotActive = [&](const std::vector<unsigned short>& comps, std::initializer_list<DotJob> jobs) {
    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
      su2double local[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, global[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      int nValues = 0;
      for (const auto& job : jobs) {
        for (const auto iDim : comps) {
          const auto& a = (*job.a)[iDim];
          const auto& b = (*job.b)[iDim];
          for (unsigned long k = 0; k < a.size(); k++) local[nValues] += a[k]*b[k];
          nValues++;
        }
      }
      SU2_MPI::Allreduce(local, global, nValues, MPI_DOUBLE, MPI_SUM, SU2_MPI::GetComm());
      nValues = 0;
      for (const auto& job : jobs)
        for (const auto iDim : comps) (*job.out)[iDim] = global[nValues++];
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS
  };

  /*--- RHS of component iDim, with the gradient of the non-orthogonal correction. ---*/

  auto RefreshRhs = [&](unsigned short iDim) {
    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (const auto iPoint : gradPoints[iDim]) {
      su2double source_i = nodes->GetLangevinSourceTerms(iPoint, iDim);
      su2double grad_i[3] = {0.0, 0.0, 0.0};
      for (unsigned short iNode = 0; iNode < geometry->nodes->GetnPoint(iPoint); iNode++) {
        auto jPoint = geometry->nodes->GetPoint(iPoint, iNode);
        auto iEdge = geometry->nodes->GetEdge(iPoint, iNode);
        auto* normal = geometry->edges->GetNormal(iEdge);
        su2double sign = (geometry->edges->GetNode(iEdge, 0) == iPoint) ? 1.0 : -1.0;
        su2double source_j = nodes->GetLangevinSourceTerms(jPoint, iDim);
        su2double phi_face = 0.5*(source_i + source_j);
        for (unsigned short index = 0; index < nDim; index++)
          grad_i[index] += sign * phi_face * normal[index];
      }
      for (unsigned short index = 0; index < nDim; index++)
        nodes->SetSBSPeriodicBuf(iPoint, index, grad_i[index]);
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    /*--- Complete the gradient at periodic points. ---*/

    SBSPeriodicComm(geometry, config, PERIODIC_SBS_SUM);

    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (const auto iPoint : gradPoints[iDim]) {
      su2double volume_iPoint = geometry->nodes->GetVolume(iPoint) + geometry->nodes->GetPeriodicVolume(iPoint);
      for (unsigned short index = 0; index < nDim; index++)
        nodes->SetLangevinSourceGrad(iPoint, index, nodes->GetSBSPeriodicBuf(iPoint, index) / max(volume_iPoint, 1e-10));
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    InitiateComms(geometry, config, MPI_QUANTITIES::STOCH_SOURCE_LANG_GRAD);
    CompleteComms(geometry, config, MPI_QUANTITIES::STOCH_SOURCE_LANG_GRAD);

    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
      /*--- Inactive points enter the operator as zeros. ---*/
      for (const auto iPoint : gradPoints[iDim]) {
        if (isActive[iDim][iPoint]) continue;
        nodes->SetSmoothPhat(iPoint, iDim, 0.0);
        nodes->SetSmoothShat(iPoint, iDim, 0.0);
      }

      for (const auto iPoint : activePoints[iDim]) {
        su2double tangential_i = 0.0;
        for (unsigned short iNode = 0; iNode < geometry->nodes->GetnPoint(iPoint); iNode++) {
          auto jPoint = geometry->nodes->GetPoint(iPoint, iNode);
          su2double tangential_ij = 0.0;
          for (unsigned short index = 0; index < nDim; index++) {
            su2double mean_grad = 0.5*(nodes->GetLangevinSourceGrad(iPoint, index) + nodes->GetLangevinSourceGrad(jPoint, index));
            tangential_ij += mean_grad * nodes->GetSmoothingBetaVec(iPoint, iNode, index);
          }
          tangential_i += tangential_ij;
        }
        nodes->SetSBSPeriodicBuf(iPoint, 0, tangential_i);
      }
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    SBSPeriodicComm(geometry, config, PERIODIC_SBS_SUM);

    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (unsigned long k = 0; k < activePoints[iDim].size(); k++) {
      const auto iPoint = activePoints[iDim][k];
      bRhs[iDim][k] = nodes->GetLangevinSourceTermsOld(iPoint, iDim) + nodes->GetSBSPeriodicBuf(iPoint, 0);
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS
  };

  /*--- Jacobi-preconditioned BiCGSTAB, components solved in lockstep sharing the communications. ---*/

  std::array<unsigned short, 3> totalIter{}, printIter{}, blockIter{};
  std::array<bool, 3> converged{}, needRestart{};
  for (unsigned short iDim = 0; iDim < nDim; iDim++) needRestart[iDim] = true;

  /*--- Convergence history, printed per component at the end. ---*/
  std::array<std::vector<std::pair<unsigned short, su2double>>, 3> history;

  std::vector<unsigned short> comps;

  auto IsDone = [&](unsigned short iDim) { return converged[iDim] || totalIter[iDim] >= maxIter; };

  /*--- Components that break down restart their block. ---*/
  auto DropBrokenDown = [&](const std::array<su2double, 3>& denom) {
    std::vector<unsigned short> kept;
    for (const auto iDim : comps) {
      if (fabs(denom[iDim]) < eps_breakdown) needRestart[iDim] = true;
      else kept.push_back(iDim);
    }
    comps = kept;
  };

  while (true) {

    /*--- (Re)start the block of the components that need it: RHS and r0 = b - A*x. ---*/

    comps.clear();
    for (unsigned short iDim = 0; iDim < nDim; iDim++)
      if (!IsDone(iDim) && needRestart[iDim]) comps.push_back(iDim);

    if (!comps.empty()) {

      InitiateComms(geometry, config, MPI_QUANTITIES::STOCH_SOURCE_LANG);
      CompleteComms(geometry, config, MPI_QUANTITIES::STOCH_SOURCE_LANG);

      for (const auto iDim : comps) RefreshRhs(iDim);

      ComputeMatVec(comps, [&](unsigned long j, unsigned short iDim){ return nodes->GetLangevinSourceTerms(j, iDim); }, rVec);

      BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
      for (const auto iDim : comps) {
        for (unsigned long k = 0; k < activePoints[iDim].size(); k++) {
          rVec[iDim][k] = bRhs[iDim][k] - rVec[iDim][k];
          rhat0Vec[iDim][k] = rVec[iDim][k];
          /*--- p_0 = v_0 = 0. ---*/
          pVec[iDim][k] = 0.0;
          vVec[iDim][k] = 0.0;
        }
      }
      END_SU2_OMP_SAFE_GLOBAL_ACCESS

      DotActive(comps, {{&rVec, &rVec, &globalResNorm}});

      BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
      for (const auto iDim : comps) {
        globalResNorm[iDim] = (global_nPointLES[iDim]==0) ? su2double(0.0) : sqrt(globalResNorm[iDim] / global_nPointLES[iDim]);
        globalRho[iDim] = 1.0; globalAlpha[iDim] = 1.0; globalOmega[iDim] = 1.0;
      }
      END_SU2_OMP_SAFE_GLOBAL_ACCESS

      for (const auto iDim : comps) {
        /*--- A restart counts as an iteration, so that the loop always progresses. ---*/
        totalIter[iDim]++;
        if (log10(globalResNorm[iDim]) < tol) converged[iDim] = true;
        blockIter[iDim] = 0;
        needRestart[iDim] = false;
      }
    }

    /*--- One BiCGSTAB step for the components still iterating. ---*/

    comps.clear();
    for (unsigned short iDim = 0; iDim < nDim; iDim++)
      if (!IsDone(iDim) && !needRestart[iDim]) comps.push_back(iDim);

    if (comps.empty()) break;

    SU2_OMP_SAFE_GLOBAL_ACCESS(for (const auto iDim : comps) globalRhoPrev[iDim] = globalRho[iDim];)
    DotActive(comps, {{&rhat0Vec, &rVec, &globalRho}});
    DropBrokenDown(globalRho);
    if (comps.empty()) continue;

    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (const auto iDim : comps) {
      const su2double beta = (globalRho[iDim]/globalRhoPrev[iDim]) * (globalAlpha[iDim]/globalOmega[iDim]);
      for (unsigned long k = 0; k < activePoints[iDim].size(); k++) {
        const auto iPoint = activePoints[iDim][k];
        pVec[iDim][k] = rVec[iDim][k] + beta*(pVec[iDim][k] - globalOmega[iDim]*vVec[iDim][k]);
        nodes->SetSmoothPhat(iPoint, iDim, pVec[iDim][k] / nodes->GetSmoothingDiag(iPoint));
      }
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    InitiateComms(geometry, config, MPI_QUANTITIES::SMOOTH_PHAT);
    CompleteComms(geometry, config, MPI_QUANTITIES::SMOOTH_PHAT);

    ComputeMatVec(comps, [&](unsigned long j, unsigned short iDim){ return nodes->GetSmoothPhat(j, iDim); }, vVec);

    DotActive(comps, {{&rhat0Vec, &vVec, &globalR0V}});
    DropBrokenDown(globalR0V);
    if (comps.empty()) continue;
    SU2_OMP_SAFE_GLOBAL_ACCESS(for (const auto iDim : comps) globalAlpha[iDim] = globalRho[iDim] / globalR0V[iDim];)

    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS
    for (const auto iDim : comps) {
      for (unsigned long k = 0; k < activePoints[iDim].size(); k++) {
        const auto iPoint = activePoints[iDim][k];
        sVec[iDim][k] = rVec[iDim][k] - globalAlpha[iDim]*vVec[iDim][k];
        nodes->SetSmoothShat(iPoint, iDim, sVec[iDim][k] / nodes->GetSmoothingDiag(iPoint));
      }
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    InitiateComms(geometry, config, MPI_QUANTITIES::SMOOTH_SHAT);
    CompleteComms(geometry, config, MPI_QUANTITIES::SMOOTH_SHAT);

    ComputeMatVec(comps, [&](unsigned long j, unsigned short iDim){ return nodes->GetSmoothShat(j, iDim); }, tVec);

    DotActive(comps, {{&tVec, &sVec, &globalTS}, {&tVec, &tVec, &globalTT}});
    DropBrokenDown(globalTT);
    if (comps.empty()) continue;
    SU2_OMP_SAFE_GLOBAL_ACCESS(for (const auto iDim : comps) globalOmega[iDim] = globalTS[iDim] / globalTT[iDim];)

    BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
      su2double localResNorm[3] = {0.0, 0.0, 0.0}, globalResNormSq[3] = {0.0, 0.0, 0.0};
      for (size_t iComp = 0; iComp < comps.size(); iComp++) {
        const auto iDim = comps[iComp];
        for (unsigned long k = 0; k < activePoints[iDim].size(); k++) {
          const auto iPoint = activePoints[iDim][k];
          su2double source_i = nodes->GetLangevinSourceTerms(iPoint, iDim);
          su2double phat = nodes->GetSmoothPhat(iPoint, iDim);
          su2double shat = nodes->GetSmoothShat(iPoint, iDim);
          source_i += globalAlpha[iDim]*phat + globalOmega[iDim]*shat;
          nodes->SetLangevinSourceTerms(iPoint, iDim, source_i);
          rVec[iDim][k] = sVec[iDim][k] - globalOmega[iDim]*tVec[iDim][k];
          localResNorm[iComp] += pow(rVec[iDim][k], 2);
        }
      }
      SU2_MPI::Allreduce(localResNorm, globalResNormSq, static_cast<int>(comps.size()), MPI_DOUBLE, MPI_SUM, SU2_MPI::GetComm());
      for (size_t iComp = 0; iComp < comps.size(); iComp++) {
        const auto iDim = comps[iComp];
        globalResNorm[iDim] = (global_nPointLES[iDim]==0) ? su2double(0.0) : sqrt(globalResNormSq[iComp] / global_nPointLES[iDim]);
      }
    }
    END_SU2_OMP_SAFE_GLOBAL_ACCESS

    for (const auto iDim : comps) {
      blockIter[iDim]++; totalIter[iDim]++; printIter[iDim]++;

      /*--- Record the first, every 10th and the last iteration. ---*/
      const bool isConverged = (log10(globalResNorm[iDim]) < tol || totalIter[iDim] == maxIter);
      const bool printConvergence = (printIter[iDim] == 1) || (printIter[iDim] % 10 == 0) || isConverged;

      if (printConvergence) {
        SU2_OMP_MASTER
        if (rank == MASTER_NODE) history[iDim].emplace_back(printIter[iDim], log10(globalResNorm[iDim]));
        END_SU2_OMP_MASTER
      }

      converged[iDim] = isConverged;
      if (blockIter[iDim] >= gradRefreshInterval) needRestart[iDim] = true;
    }
  }

  for (unsigned short iDim = 0; iDim < nDim; iDim++) {

    SU2_OMP_MASTER
    if (rank == MASTER_NODE) {
      cout << "\nResidual of Laplacian smoothing along dimension " << iDim+1
           << "\n---------------------------------"
           << "\n   Iter       RMS Residual"
           << "\n---------------------------------" << endl;
      for (const auto& record : history[iDim]) {
        cout << "  "
             << std::setw(5) << record.first
             << "       "
             << std::setw(12) << std::fixed << std::setprecision(6) << record.second
             << endl;
      }
      cout << "---------------------------------" << endl;
    }
    END_SU2_OMP_MASTER

    {

        /*--- Scale source terms for variance preservation. ---*/

        su2double mean_check_old = 0.0, var_check_old = 0.0;
        su2double mean_check_new = 0.0, var_check_new = 0.0;
        su2double mean_check_notSmoothed = 0.0, var_check_notSmoothed = 0.0;

        SU2_OMP_FOR_(schedule(static, omp_chunk_size) SU2_NOWAIT)
        for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
          su2double source_notSmoothed = nodes->GetLangevinSourceTermsOld(iPoint, iDim);
          if (source_notSmoothed > 3.0*sourceLim) continue;
          su2double source = nodes->GetLangevinSourceTerms(iPoint, iDim);
          mean_check_old += source;
          var_check_old += pow(source, 2);
          mean_check_notSmoothed += source_notSmoothed;
          var_check_notSmoothed += pow(source_notSmoothed, 2);
        }
        END_SU2_OMP_FOR

        if (config->GetSBSParam().besselScaleFactor) {
          SU2_OMP_FOR_(schedule(static, omp_chunk_size) SU2_NOWAIT)
          for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
            /*--- Computed once during the matrix assembly, see above. ---*/
            const su2double integral = nodes->GetBesselIntegral(iPoint);
            su2double scaleFactor = 1.0 / sqrt(max(integral, 1e-10));
            su2double source = nodes->GetLangevinSourceTerms(iPoint, iDim);
            source *= scaleFactor;
            if (source < -sourceLim || source > sourceLim) source = 0.0;
            mean_check_new += source;
            var_check_new += pow(source, 2);
            nodes->SetLangevinSourceTerms(iPoint, iDim, source);
          }
          END_SU2_OMP_FOR
        }

        SU2_OMP_SAFE_GLOBAL_ACCESS(globalChecks = {0, 0, 0, 0, 0, 0};)

        atomicAdd(mean_check_old, globalChecks[0]);
        atomicAdd(var_check_old, globalChecks[1]);
        atomicAdd(mean_check_notSmoothed, globalChecks[2]);
        atomicAdd(var_check_notSmoothed, globalChecks[3]);
        atomicAdd(mean_check_new, globalChecks[4]);
        atomicAdd(var_check_new, globalChecks[5]);

        BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
          auto tmp = globalChecks;
          SU2_MPI::Allreduce(tmp.data(), globalChecks.data(), tmp.size(), MPI_DOUBLE, MPI_SUM, SU2_MPI::GetComm());
        }
        END_SU2_OMP_SAFE_GLOBAL_ACCESS

        const auto invDenom = 1.0 / max(global_nPointLES[iDim], 1ul);
        mean_check_old = globalChecks[0] * invDenom;
        var_check_old = globalChecks[1] * invDenom - pow(mean_check_old, 2);

        if (!config->GetSBSParam().besselScaleFactor) {
          /*--- Standardize with the global statistics of the active points. ---*/
          const su2double invStd = 1.0/sqrt(max(var_check_old, 1e-10));
          SU2_OMP_FOR_(schedule(static, omp_chunk_size) SU2_NOWAIT)
          for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++) {
            if (nodes->GetLangevinSourceTermsOld(iPoint, iDim) > 3.0*sourceLim) continue;
            su2double source = (nodes->GetLangevinSourceTerms(iPoint, iDim) - mean_check_old) * invStd;
            if (source < -sourceLim || source > sourceLim) source = 0.0;
            mean_check_new += source;
            var_check_new += pow(source, 2);
            nodes->SetLangevinSourceTerms(iPoint, iDim, source);
          }
          END_SU2_OMP_FOR

          /*--- Statistics after scaling, for the diagnostics. ---*/
          SU2_OMP_SAFE_GLOBAL_ACCESS(globalChecks[4] = 0.0; globalChecks[5] = 0.0;)
          atomicAdd(mean_check_new, globalChecks[4]);
          atomicAdd(var_check_new, globalChecks[5]);
          BEGIN_SU2_OMP_SAFE_GLOBAL_ACCESS {
            su2double tmp[2] = {globalChecks[4], globalChecks[5]};
            SU2_MPI::Allreduce(tmp, &globalChecks[4], 2, MPI_DOUBLE, MPI_SUM, SU2_MPI::GetComm());
          }
          END_SU2_OMP_SAFE_GLOBAL_ACCESS
        }

        SU2_OMP_MASTER
        if (rank == MASTER_NODE && config->GetSBSParam().stochSourceDiagnostics) {
          mean_check_notSmoothed = globalChecks[2] * invDenom;
          var_check_notSmoothed = globalChecks[3] * invDenom - pow(mean_check_notSmoothed, 2);
          mean_check_new = globalChecks[4] * invDenom;
          var_check_new = globalChecks[5] * invDenom - pow(mean_check_new, 2);

          cout << "Mean of stochastic source term in Langevin equations:";
          cout << "\n   Uncorrelated            --> " << mean_check_notSmoothed;
          cout << "\n   Smoothed before scaling --> " << mean_check_old;
          cout << "\n   Smoothed after scaling  --> " << mean_check_new;
          cout << "\nVariance of stochastic source term in Langevin equations:";
          cout << "\n   Uncorrelated            --> " << var_check_notSmoothed;
          cout << "\n   Smoothed before scaling --> " << var_check_old;
          cout << "\n   Smoothed after scaling  --> " << var_check_new << '\n' << endl;
        }
        END_SU2_OMP_MASTER
    }
  }

}

void CTurbSSTSolver::BC_Isothermal_Wall(CGeometry *geometry, CSolver **solver_container, CNumerics *conv_numerics,
                                        CNumerics *visc_numerics, CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  BC_HeatFlux_Wall(geometry, solver_container, conv_numerics, visc_numerics, config, val_marker);

}

void CTurbSSTSolver::BC_Inlet(CGeometry *geometry, CSolver **solver_container, CNumerics*, CNumerics*,
                              CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  auto* flowSolver = solver_container[FLOW_SOL];

  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {
    const auto* V_inlet = flowSolver->GetCharacPrimVar(val_marker, iVertex);

    /*--- Zero-initialized: the Langevin variables of stochastic backscatter (if any) enter at zero. ---*/
    su2double Inlet_Vars[MAXNVAR] = {0.0};
    if (config->GetInlet_Profile_From_File()) {
      /*--- Non-dimensionalize Inlet_TurbVars if Inlet-Files are used. ---*/
      Inlet_Vars[0] = Inlet_TurbVars[val_marker][iVertex][0] / pow(config->GetVelocity_Ref(), 2);
      Inlet_Vars[1] = Inlet_TurbVars[val_marker][iVertex][1] * config->GetViscosity_Ref() /
                      (config->GetDensity_Ref() * pow(config->GetVelocity_Ref(), 2));
    } else {
      /*--- Obtain fluid model for computing the  kine and omega to impose at the inlet boundary. ---*/
      CFluidModel* FluidModel = flowSolver->GetFluidModel();

      /*--- Obtain flow velocity vector at inlet boundary node ---*/

      const su2double* Velocity_Inlet = &V_inlet[prim_idx.Velocity()];
      su2double Density_Inlet;
      if (config->GetKind_Regime() == ENUM_REGIME::COMPRESSIBLE) {
        Density_Inlet = V_inlet[prim_idx.Density()];
        FluidModel->SetTDState_Prho(V_inlet[prim_idx.Pressure()], Density_Inlet);
      } else {
        const su2double* Scalar_Inlet = nullptr;
        if (config->GetKind_Species_Model() != SPECIES_MODEL::NONE) {
          Scalar_Inlet = config->GetInlet_SpeciesVal(config->GetMarker_All_TagBound(val_marker));
        }
        FluidModel->SetTDState_T(V_inlet[prim_idx.Temperature()], Scalar_Inlet);
        Density_Inlet = FluidModel->GetDensity();
      }
      const su2double Laminar_Viscosity_Inlet = FluidModel->GetLaminarViscosity();
      const su2double* Turb_Properties = config->GetInlet_TurbVal(config->GetMarker_All_TagBound(val_marker));
      const su2double Intensity = Turb_Properties[0];
      const su2double viscRatio = Turb_Properties[1];
      const su2double VelMag2 = GeometryToolbox::SquaredNorm(nDim, Velocity_Inlet);

      Inlet_Vars[0] = 3.0 / 2.0 * (VelMag2 * pow(Intensity, 2));
      Inlet_Vars[1] = Density_Inlet * Inlet_Vars[0] / (Laminar_Viscosity_Inlet * viscRatio);

      if (config->GetSSTFreeStreamFromOptions()) {
        const auto turbVars = config->GetSSTFreeStreamTurbVars(sqrt(VelMag2), Density_Inlet, Laminar_Viscosity_Inlet,
                                                               viscRatio, true);
        Inlet_Vars[0] = turbVars[0];
        Inlet_Vars[1] = turbVars[1];
      }
    }
    for (auto iVar = 0u; iVar < nVar; iVar++) ghostNodes->SetSolution(iVertex, iVar, Inlet_Vars[iVar]);

    SetGhostPrimitives(iVertex, V_inlet);

    SetGhostGeometry(geometry, val_marker, iVertex);
  }
  END_SU2_OMP_FOR

  /*--- The diffusive term at this boundary causes serious convergence problems. ---*/
  BoundaryFlux(geometry, solver_container, config,
               ScalarFluxOptions::BoundaryConvective(*config, config->GetBounded_Turb()), val_marker);
}

void CTurbSSTSolver::BC_Outlet(CGeometry *geometry, CSolver **solver_container, CNumerics*, CNumerics*,
                               CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  auto* flowSolver = solver_container[FLOW_SOL];

  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {
    const auto iPoint = geometry->vertex[val_marker][iVertex]->GetNode();

    /*--- Neumann: the turbulent variable is copied from the interior before computing the flux. ---*/
    for (auto iVar = 0u; iVar < nVar; iVar++) ghostNodes->SetSolution(iVertex, iVar, nodes->GetSolution(iPoint, iVar));

    SetGhostPrimitives(iVertex, flowSolver->GetCharacPrimVar(val_marker, iVertex));

    SetGhostGeometry(geometry, val_marker, iVertex);
  }
  END_SU2_OMP_FOR

  /*--- The diffusive term at this boundary causes serious convergence problems. ---*/
  BoundaryFlux(geometry, solver_container, config,
               ScalarFluxOptions::BoundaryConvective(*config, config->GetBounded_Turb()), val_marker);
}


void CTurbSSTSolver::BC_Far_Field(CGeometry *geometry, CSolver **solver_container, CNumerics*, CNumerics*,
                                  CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  auto* flowSolver = solver_container[FLOW_SOL];

  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) {
    for (auto iVar = 0u; iVar < nVar; iVar++) ghostNodes->SetSolution(iVertex, iVar, Solution_Inf[iVar]);

    SetGhostPrimitives(iVertex, flowSolver->GetCharacPrimVar(val_marker, iVertex));

    SetGhostGeometry(geometry, val_marker, iVertex);
  }
  END_SU2_OMP_FOR

  BoundaryFlux(geometry, solver_container, config,
               ScalarFluxOptions::BoundaryConvective(*config, config->GetBounded_Turb()), val_marker);
}

void CTurbSSTSolver::BC_Inlet_MixingPlane(CGeometry *geometry, CSolver **solver_container, CNumerics*,
                                          CNumerics*, CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  auto* flowSolver = solver_container[FLOW_SOL];
  const auto nSpanWiseSections = config->GetnSpanWiseSections();

  /*--- The span loop below reaches a vertex of val_marker through GetOldVertex, which need not
   * cover every one of them, so every vertex starts skipped and only the ones actually filled
   * are cleared. ---*/
  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) ghostSkip[iVertex] = true;
  END_SU2_OMP_FOR

  for (auto iSpan = 0u; iSpan < nSpanWiseSections; iSpan++){
    const auto extAverageKine = flowSolver->GetMixingState(val_marker, iSpan, 6);
    const auto extAverageOmega = flowSolver->GetMixingState(val_marker, iSpan, 7);
    su2double solution_j[MAXNVAR] = {0.0};
    solution_j[0] = extAverageKine;
    solution_j[1] = extAverageOmega;

    SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
    for (auto iVertex = 0u; iVertex < geometry->GetnVertexSpan(val_marker,iSpan); iVertex++) {

      /*--- find the node related to the vertex ---*/
      const auto iPoint = geometry->turbovertex[val_marker][iSpan][iVertex]->GetNode();

      /*--- using the other vertex information for retrieving some information ---*/
      const auto oldVertex = geometry->turbovertex[val_marker][iSpan][iVertex]->GetOldVertex();

      /*--- Index of the closest interior node ---*/
      const auto Point_Normal = geometry->vertex[val_marker][oldVertex]->GetNormal_Neighbor();

      for (auto iVar = 0u; iVar < nVar; iVar++) ghostNodes->SetSolution(oldVertex, iVar, solution_j[iVar]);

      SetGhostPrimitives(oldVertex, flowSolver->GetCharacPrimVar(val_marker, oldVertex));

      SetGhostGeometry(geometry, val_marker, oldVertex);

      SetGhostDiffusionState(geometry, oldVertex, iPoint, Point_Normal);

      /*--- SetBlendingFunc derives F1 from the wall distance and the viscous state, neither of
       * which a ghost point has, so its row takes the interior point's own value. ---*/
      ghostNodes->SetF1blending(oldVertex, nodes->GetF1blending(iPoint));
    }
    END_SU2_OMP_FOR
  }

  BoundaryFlux(geometry, solver_container, config, ScalarFluxOptions::BoundaryFull(*config), val_marker);
}

void CTurbSSTSolver::BC_Inlet_Turbo(CGeometry *geometry, CSolver **solver_container, CNumerics*,
                                    CNumerics*, CConfig *config, unsigned short val_marker) {
  SU2_ZONE_SCOPED

  auto* flowSolver = solver_container[FLOW_SOL];
  const auto nSpanWiseSections = config->GetnSpanWiseSections();

  /*--- Quantities for computing the  kine and omega to impose at the inlet boundary. ---*/
  CFluidModel *FluidModel = flowSolver->GetFluidModel();

  su2double Intensity = config->GetTurbulenceIntensity_FreeStream();
  su2double viscRatio = config->GetTurb2LamViscRatio_FreeStream();

  /*--- The span loop below reaches a vertex of val_marker through GetOldVertex, which need not
   * cover every one of them, so every vertex starts skipped and only the ones actually filled
   * are cleared. ---*/
  SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
  for (auto iVertex = 0u; iVertex < geometry->nVertex[val_marker]; iVertex++) ghostSkip[iVertex] = true;
  END_SU2_OMP_FOR

  for (auto iSpan = 0u; iSpan < nSpanWiseSections; iSpan++){

    /*--- Compute the inflow kine and omega using the span wise averge quntities---*/

    su2double rho       = flowSolver->GetAverageDensity(val_marker, iSpan);
    su2double pressure  = flowSolver->GetAveragePressure(val_marker, iSpan);

    FluidModel->SetTDState_Prho(pressure, rho);
    su2double muLam = FluidModel->GetLaminarViscosity();

    su2double VelMag2 = GeometryToolbox::SquaredNorm(nDim, flowSolver->GetAverageTurboVelocity(val_marker, iSpan));

    /*--- Imposed k from the intensity, omega from the imposed k and the viscosity ratio. ---*/
    su2double kine_b  = 3.0/2.0*(VelMag2*Intensity*Intensity);
    su2double omega_b = rho*kine_b/(muLam*viscRatio);

    if (config->GetSSTFreeStreamFromOptions()) {
      const auto turbVars = config->GetSSTFreeStreamTurbVars(sqrt(VelMag2), rho, muLam, viscRatio, true);
      kine_b = turbVars[0];
      omega_b = turbVars[1];
    }

    /*--- Sized for all nVar: the Langevin variables of stochastic backscatter (if any) are zero. ---*/
    su2double solution_j[MAXNVAR] = {0.0};
    solution_j[0] = kine_b;
    solution_j[1] = omega_b;

    SU2_OMP_FOR_STAT(OMP_MIN_SIZE)
    for (auto iVertex = 0u; iVertex < geometry->GetnVertexSpan(val_marker,iSpan); iVertex++) {

      /*--- find the node related to the vertex ---*/
      const auto iPoint = geometry->turbovertex[val_marker][iSpan][iVertex]->GetNode();

      /*--- using the other vertex information for retrieving some information ---*/
      const auto oldVertex = geometry->turbovertex[val_marker][iSpan][iVertex]->GetOldVertex();

      /*--- Index of the closest interior node ---*/
      const auto Point_Normal = geometry->vertex[val_marker][oldVertex]->GetNormal_Neighbor();

      for (auto iVar = 0u; iVar < nVar; iVar++) ghostNodes->SetSolution(oldVertex, iVar, solution_j[iVar]);

      SetGhostPrimitives(oldVertex, flowSolver->GetCharacPrimVar(val_marker, oldVertex));

      SetGhostGeometry(geometry, val_marker, oldVertex);

      SetGhostDiffusionState(geometry, oldVertex, iPoint, Point_Normal);

      /*--- SetBlendingFunc derives F1 from the wall distance and the viscous state, neither of
       * which a ghost point has, so its row takes the interior point's own value. ---*/
      ghostNodes->SetF1blending(oldVertex, nodes->GetF1blending(iPoint));
    }
    END_SU2_OMP_FOR
  }

  BoundaryFlux(geometry, solver_container, config, ScalarFluxOptions::BoundaryFull(*config), val_marker);
}

void CTurbSSTSolver::BC_Fluid_Interface(CGeometry *geometry, CSolver **solver_container, CNumerics*,
                                        CNumerics*, CConfig *config) {
  SU2_ZONE_SCOPED

  if (solver_container[FLOW_SOL] == nullptr) return;

  const auto optConv = ScalarFluxOptions::BoundaryConvective(*config, config->GetBounded_Turb());
  const auto optVisc = ScalarFluxOptions::BoundaryDiffusive(*config, true);

  /*--- SetBlendingFunc derives F1 from the wall distance and the viscous state, neither of which
   * a ghost point has, so its row takes the interior point's own value. ---*/
  const auto fillGhostExtras = [&](unsigned long iVertex, unsigned long iPoint) {
    ghostNodes->SetF1blending(iVertex, nodes->GetF1blending(iPoint));
  };

  DispatchScheme<CScalarFlux_SST, 2, 5>(config, [&](auto tag) {
    FluidInterfaceFluxResidual<typename decltype(tag)::type>(geometry, solver_container, config, optConv, optVisc,
                                                             fillGhostExtras);
  });
}

void CTurbSSTSolver::SetInletAtVertex(const su2double *val_inlet,
                                     unsigned short iMarker,
                                     unsigned long iVertex) {
  SU2_ZONE_SCOPED

  Inlet_TurbVars[iMarker][iVertex][0] = val_inlet[nDim+2+nDim];
  Inlet_TurbVars[iMarker][iVertex][1] = val_inlet[nDim+2+nDim+1];

}

su2double CTurbSSTSolver::GetInletAtVertex(unsigned short iMarker, unsigned long iVertex,
                                           const CGeometry* geometry, su2double* val_inlet) const {
  SU2_ZONE_SCOPED
  const auto tke_position = nDim + 2 + nDim;
  const auto omega_position = tke_position + 1;
  val_inlet[tke_position] = Inlet_TurbVars[iMarker][iVertex][0];
  val_inlet[omega_position] = Inlet_TurbVars[iMarker][iVertex][1];

  /*--- Compute boundary face area for this vertex. ---*/

  su2double Normal[MAXNDIM] = {0.0};
  geometry->vertex[iMarker][iVertex]->GetNormal(Normal);
  return GeometryToolbox::Norm(nDim, Normal);}

void CTurbSSTSolver::SetUniformInlet(const CConfig* config, unsigned short iMarker) {
  SU2_ZONE_SCOPED
  if (config->GetMarker_All_KindBC(iMarker) == INLET_FLOW) {
    for (unsigned long iVertex = 0; iVertex < nVertex[iMarker]; iVertex++) {
      Inlet_TurbVars[iMarker][iVertex][0] = GetTke_Inf();
      Inlet_TurbVars[iMarker][iVertex][1] = GetOmega_Inf();
    }
  }

}

void CTurbSSTSolver::ComputeUnderRelaxationFactor(CSolver** solver_container, const CConfig *config) {
  SU2_ZONE_SCOPED

  if (config->GetSBSParam().StochasticBackscatter) return;

  const su2double allowableRatio = config->GetMaxUpdateFractionSST();

  ComputeUnderRelaxationFactorHelper(solver_container, allowableRatio);
}
