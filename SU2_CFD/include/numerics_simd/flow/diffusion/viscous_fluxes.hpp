/*!
 * \file viscous_fluxes.hpp
 * \brief Decorator classes for computation of viscous fluxes.
 * \author P. Gomes, C. Pederson, A. Bueno, F. Palacios, T. Economon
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

#pragma once

#include "../../CNumericsSIMD.hpp"
#include "../../util.hpp"
#include "../variables.hpp"
#include "common.hpp"

/*!
 * \class CNoViscousFlux
 * \ingroup ViscDiscr
 * \brief Numerics classes that accept a compile-time decorator should use this
 * class template as a "do-nothing" decorator and as a link to the interface when
 * they are not being decorated.
 * Compile-time decoration works by specifying the base class as a template parameter.
 * Then the class being decorated should call a method of its base class to add some
 * contribution to the flux/source and Jacobians just before writting the results to
 * CSysVector and CSysMatrix. The mechanism can be used to chain any number of classes
 * at compile-time, but its main purpose is to combine convective and viscous fluxes
 * in the most (nearly) efficient way.
 */
template<size_t NDIM>
class CNoViscousFlux : public CNumericsSIMD {
protected:
  static constexpr size_t nDim = NDIM;
  static constexpr size_t nPrimVar = 0;

  template<class... Ts>
  CNoViscousFlux(Ts&...) {}

  /*!
   * \brief Empty method, real decorators should take as arguments whatever
   * the decorated class can pass them to avoid expensive data accesses.
   */
  template<class... Ts>
  void viscousTerms(Ts&...) const {}
};

/*!
 * \class CCompressibleViscousFluxBase
 * \ingroup ViscDiscr
 * \brief Decorator class to add viscous fluxes (compressible flow).
 */
template<size_t NDIM, class Derived>
class CCompressibleViscousFluxBase : public CNumericsSIMD {
protected:
  static constexpr size_t nDim = NDIM;
  static constexpr size_t nPrimVarGrad = nDim+1;

  const su2double gamma;
  const su2double gasConst;
  const su2double prandtlTurb;
  const bool correct;
  const bool useSA_QCR;
  const bool wallFun;
  const bool uq;
  const bool tkeInStress; /*!< \brief -2/3 rho k in the Boussinesq stress (standard SST versions without UQ). */
  const bool tkeInEnergy;
  const bool uq_permute;
  const size_t uq_eigval_comp;
  const su2double uq_delta_b;
  const su2double uq_urlx;

  const CVariable* turbVars;

  /*--- Stochastic Backscatter Model and FILTER_STRESSES, as in CAvgGrad_Base. ---*/
  const bool lesFVM;        /*!< \brief SOLVER= LES: stochastic variables stored by the flow solver, k = 1. */
  const bool stochStress;   /*!< \brief Add the stochastic stress. */
  const bool filterStress;  /*!< \brief Subtract the filtered (mean strain) part of the eddy viscosity stress. */
  const bool hybridSST;
  const bool useMeanTurb;
  const bool tkeStrain;
  const bool dampStochTerm;
  const bool dampTimeFiltering;
  const bool modeledFraction; /*!< \brief Modeled fraction stored by the SST solver. */
  const bool sbsInBox; /*!< \brief Stochastic stress confined to the SBS_IN_BOX box. */
  const unsigned short stochSourceType;
  const su2double sbsCmag;
  const su2double constDES;

  /*!
   * \brief Constructor, initialize constants and booleans.
   */
  CCompressibleViscousFluxBase(const CConfig& config, int iMesh,
                               const CVariable* turbVars_) :
    gamma(config.GetGamma()),
    gasConst(config.GetGas_ConstantND()),
    prandtlTurb(config.GetPrandtl_Turb()),
    correct(iMesh == MESH_0),
    useSA_QCR(config.GetSAParsedOptions().qcr2000),
    wallFun(config.GetWall_Functions()),
    uq(config.GetSSTParsedOptions().uq),
    tkeInStress(config.GetSSTParsedOptions().tkeInStress),
    tkeInEnergy(config.GetKind_Turb_Model() == TURB_MODEL::SST),
    uq_permute(config.GetUQ_Permute()),
    uq_eigval_comp(config.GetEig_Val_Comp()),
    uq_delta_b(config.GetUQ_Delta_B()),
    uq_urlx(config.GetUQ_URLX()),
    turbVars(turbVars_),
    lesFVM(config.GetLES_FVM()),
    stochStress(config.GetSBSParam().StochasticBackscatter &&
                (config.GetLES_FVM() || config.GetKind_HybridRANSLES() != NO_HYBRIDRANSLES)),
    filterStress(config.GetSBSParam().filterStresses && config.GetKind_HybridRANSLES() != NO_HYBRIDRANSLES),
    hybridSST(IsHybridRANSLES_SST(config.GetKind_HybridRANSLES())),
    useMeanTurb(config.GetSBSParam().useMeanTurb),
    tkeStrain(config.GetSBSParam().tkeStrain),
    dampStochTerm(config.GetSBSParam().dampStochTerm),
    dampTimeFiltering(config.GetSBSParam().dampTimeFiltering),
    modeledFraction(hybridSST && config.GetSBSParam().StochasticBackscatter && !config.GetLES_FVM() &&
                    (config.GetSBSParam().dampTimeFiltering || config.GetSBSParam().dampStochTerm)),
    sbsInBox(config.GetSBSParam().StochBackscatterInBox && !config.GetLES_FVM() &&
             config.GetKind_HybridRANSLES() != NO_HYBRIDRANSLES),
    stochSourceType(config.GetSBSParam().stochSourceType),
    sbsCmag(config.GetSBSParam().SBS_Cmag),
    constDES(config.GetConst_DES()) {
  }

  /*!
   * \brief Gather a nodal value through a per-point accessor.
   */
  template<class F>
  FORCEINLINE static Double gatherPoint(const Int& iPoint, const F& get) {
    Double val;
    for (size_t k = 0; k < Double::Size; ++k) val[k] = get(iPoint[k]);
    return val;
  }

  /*!
   * \brief Modeled fraction at a point (1 if not stored).
   */
  FORCEINLINE su2double getModeledFraction(unsigned long iPoint) const {
    return modeledFraction ? turbVars->GetModeledFraction(iPoint) : su2double(1.0);
  }

  /*!
   * \brief Stochastic variable iDim at a point (CFVMFlowSolverBase::Viscous_Residual_impl).
   */
  FORCEINLINE su2double getStochVar(unsigned long iPoint, unsigned short iDim, const CNSVariable& solution) const {
    if (lesFVM) return solution.GetLangevinSourceTerms(iPoint, iDim);
    switch (stochSourceType) {
      case LANGEVIN: return turbVars->GetSolution(iPoint, (hybridSST ? 2 : 1) + iDim);
      case ORNSTEIN_UHLENBECK: return turbVars->GetOU_Process(iPoint, iDim);
      default: return turbVars->GetLangevinSourceTerms(iPoint, iDim);
    }
  }

  /*!
   * \brief Modeled k weighted by the LES sensor at a point (CAvgGrad_Base::SetStochSourceMom).
   */
  FORCEINLINE su2double getStochTke(unsigned long iPoint, const CNSVariable& solution) const {
    if (lesFVM) return 1.0;
    const su2double lesMode = solution.GetLES_Mode(iPoint);
    if (hybridSST) {
      return lesMode * (useMeanTurb ? turbVars->GetMeanTurbKinEnergy(iPoint) : turbVars->GetSolution(iPoint, 0));
    }
    const su2double nuT = useMeanTurb ? turbVars->GetMeanEddyViscosity(iPoint)
                                      : solution.GetEddyViscosity(iPoint) / solution.GetDensity(iPoint);
    if (tkeStrain) {
      su2double meanStrain[6];
      for (unsigned short iVar = 0; iVar < 6; iVar++) meanStrain[iVar] = solution.GetMeanStrainRate(iPoint, iVar);
      return lesMode * nuT * CNumerics::MeanStrainMag(meanStrain);
    }
    /*--- Bounded: the filter width is still zero before the first turbulence preprocessing. ---*/
    const su2double length = constDES * turbVars->GetDES_FilterWidth(iPoint);
    return lesMode * pow(nuT / (length > EPS ? length : su2double(EPS)), 2);
  }

  /*!
   * \brief Subtract mu_t times the LES-sensor-weighted mean strain rate from tau (FILTER_STRESSES).
   */
  template<class PrimVarType>
  FORCEINLINE void addFilteredStress(const Int& iPoint, const Int& jPoint, const PrimVarType& avgV,
                                     const CNSVariable& solution, MatrixDbl<nDim>& tau) const {
    /*--- Packed as (xx,yy,zz,xy,xz,yz). ---*/
    constexpr unsigned short packed[3][3] = {{0,3,4},{3,1,5},{4,5,2}};

    const auto lesMode = [&](unsigned long iP) { return solution.GetLES_Mode(iP); };
    const Double lesMode_i = gatherPoint(iPoint, lesMode);
    const Double lesMode_j = gatherPoint(jPoint, lesMode);

    Double scale = avgV.eddyVisc();
    if (dampTimeFiltering) {
      const auto mf = [&](unsigned long iP) { return getModeledFraction(iP); };
      scale *= 0.5 * (gatherPoint(iPoint, mf) + gatherPoint(jPoint, mf));
    }

    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      for (size_t jDim = 0; jDim < nDim; ++jDim) {
        const auto strain = [&](unsigned long iP) { return solution.GetMeanStrainRate(iP, packed[iDim][jDim]); };
        const Double meanStrain = 0.5 * (lesMode_i * gatherPoint(iPoint, strain) + lesMode_j * gatherPoint(jPoint, strain));
        tau(iDim,jDim) -= scale * meanStrain;
      }
    }
  }

  /*!
   * \brief Add the momentum and energy fluxes of the (antisymmetric) stochastic stress.
   * \note Not added to tau: viscousFlux assumes a symmetric tensor. Same convention as CAvgGrad_Base,
   *       momentum flux sum_j S(j,i) n_j and energy flux sum_j n_j sum_i S(j,i) u_i.
   */
  template<class PrimVarType, size_t nVar>
  FORCEINLINE void addStochasticFlux(const Int& iPoint, const Int& jPoint, const PrimVarType& avgV,
                                     const CNSVariable& solution, const VectorDbl<nDim>& unitNormal,
                                     VectorDbl<nVar>& viscFlux) const {
    /*--- As the classic numerics: 3 components with SOLVER= LES, nDim with hybrid RANS/LES. ---*/
    const unsigned short nStoch = lesFVM ? 3 : nDim;
    Double psi[3] = {0.0, 0.0, 0.0};
    for (unsigned short iDim = 0; iDim < nStoch; ++iDim) {
      const auto var = [&](unsigned long iP) { return getStochVar(iP, iDim, solution); };
      psi[iDim] = 0.5 * (gatherPoint(iPoint, var) + gatherPoint(jPoint, var));
    }

    const auto tke = [&](unsigned long iP) { return getStochTke(iP, solution); };
    Double coeff = sbsCmag * 0.5 * avgV.density() * (gatherPoint(iPoint, tke) + gatherPoint(jPoint, tke));
    if (dampStochTerm) {
      const auto mf = [&](unsigned long iP) { return getModeledFraction(iP); };
      coeff *= 0.5 * (gatherPoint(iPoint, mf) + gatherPoint(jPoint, mf));
    }
    /*--- Zero outside the SBS_IN_BOX box. ---*/
    if (sbsInBox) {
      const auto box = [&](unsigned long iP) { return turbVars->GetSBSInBox(iP); };
      coeff *= 0.5 * (gatherPoint(iPoint, box) + gatherPoint(jPoint, box));
    }

    Double S[3][3];
    S[0][0] = S[1][1] = S[2][2] = 0.0;
    S[0][1] = coeff * psi[2];  S[1][0] = -S[0][1];
    S[0][2] = -coeff * psi[1]; S[2][0] = -S[0][2];
    S[1][2] = coeff * psi[0];  S[2][1] = -S[1][2];

    for (size_t jDim = 0; jDim < nDim; ++jDim) {
      Double work = 0.0;
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        viscFlux(iDim+1) += S[jDim][iDim] * unitNormal(jDim);
        work += S[jDim][iDim] * avgV.velocity(iDim);
      }
      viscFlux(nDim+1) += work * unitNormal(jDim);
    }
  }

  /*!
   * \brief Add viscous contributions to flux and jacobians.
   */
  template<class PrimVarType, size_t nVar>
  FORCEINLINE void viscousTerms(const Int& iEdge,
                                const Int& iPoint,
                                const Int& jPoint,
                                const PrimVarType& avgV,
                                const CPair<PrimVarType>& V,
                                const CVariable& solution_,
                                const VectorDbl<nDim>& vector_ij,
                                const CGeometry& geometry,
                                const CConfig& config,
                                const Double& area,
                                const VectorDbl<nDim>& unitNormal,
                                bool implicit,
                                VectorDbl<nVar>& flux,
                                MatrixDbl<nVar>& jac_i,
                                MatrixDbl<nVar>& jac_j) const {

    static_assert(PrimVarType::nVar <= Derived::nPrimVar);

    /*--- Pointer on which to call the "compile-time virtual" methods. ---*/

    const auto derived = static_cast<const Derived*>(this);

    const auto& solution = static_cast<const CNSVariable&>(solution_);
    const auto& gradient = solution.GetGradient_Primitive();

    /*--- Compute distance and handle zero without "ifs" by making it large. ---*/

    auto dist2_ij = squaredNorm(vector_ij);
    Double mask = dist2_ij < EPS*EPS;
    dist2_ij += mask / (EPS*EPS);

    /*--- Compute the corrected mean gradient. ---*/

    auto avgGrad = averageGradient<nPrimVarGrad,nDim>(iPoint, jPoint, gradient);
    if(correct) correctGradient(V, vector_ij, dist2_ij, avgGrad);

    /*--- Stress and heat flux tensors. ---*/

    const Double eddyVisc = uq? Double(0.0) : avgV.eddyVisc();
    auto tau = stressTensor(avgV.laminarVisc() + eddyVisc, avgGrad);
    if(filterStress) addFilteredStress(iPoint, jPoint, avgV, solution, tau);
    if(useSA_QCR) addQCR(avgGrad, tau, eddyVisc / (avgV.laminarVisc() + eddyVisc));
    if(uq) {
      Double turb_ke = 0.5*(gatherVariables(iPoint, turbVars->GetSolution()) +
                            gatherVariables(jPoint, turbVars->GetSolution()));
      addPerturbedRSM(avgV, avgGrad, turb_ke, tau,
                      uq_eigval_comp, uq_permute, uq_delta_b, uq_urlx);
    }

    if(wallFun) addTauWall(iPoint, jPoint, solution.GetTau_Wall(), unitNormal, tau);
    Double turb_ke = 0.0;
    if(tkeInStress) {
      /*--- -2/3 rho k part of the Boussinesq stress, after the wall-function scaling. ---*/
      turb_ke = 0.5*(gatherVariables(iPoint, turbVars->GetSolution()) +
                     gatherVariables(jPoint, turbVars->GetSolution()));
      const Double kTerm = 2.0/3.0 * avgV.density() * turb_ke;
      for (size_t iDim = 0; iDim < nDim; ++iDim) tau(iDim,iDim) -= kTerm;
    }

    Double cond = derived->thermalConductivity(avgV);
    VectorDbl<nDim> heatFlux;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      heatFlux(iDim) = cond * avgGrad(0,iDim);
    }

    /*--- Projected flux. ---*/

    auto viscFlux = viscousFlux<nVar>(avgV, tau, heatFlux, unitNormal);
    if(stochStress) addStochasticFlux(iPoint, jPoint, avgV, solution, unitNormal, viscFlux);
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      viscFlux(iVar) *= area;
      flux(iVar) -= viscFlux(iVar);
    }

    if (!implicit) return;

    /*--- Flux Jacobians. ---*/

    Double dist_ij = sqrt(dist2_ij);
    auto dtau = stressTensorJacobian<nVar>(avgV, unitNormal, dist_ij);

    /*--- Energy flux Jacobian. ---*/
    auto dEdU = derived->energyJacobian(avgV, dtau, cond, area, dist_ij, iPoint, jPoint, solution);

    /*--- Update momentum and energy terms ("symmetric" part). ---*/
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      for (size_t iVar = 0; iVar < nVar; ++iVar) {
        jac_i(iDim+1,iVar) -= area * dtau(iDim,iVar);
        jac_j(iDim+1,iVar) += area * dtau(iDim,iVar);
      }
    }
    for (size_t iVar = 0; iVar < nVar; ++iVar) {
      jac_i(nDim+1,iVar) += dEdU(iVar);
      jac_j(nDim+1,iVar) -= dEdU(iVar);
    }
    /*--- "Non-symmetric" energy terms. ---*/
    Double proj = dot<nDim>(&viscFlux(1), avgV.velocity());
    Double halfOnRho = 0.5/avgV.density();
    jac_i(nDim+1,0) += halfOnRho * proj;
    jac_j(nDim+1,0) += halfOnRho * proj;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      jac_i(nDim+1,iDim+1) -= halfOnRho * viscFlux(iDim+1);
      jac_j(nDim+1,iDim+1) -= halfOnRho * viscFlux(iDim+1);
    }
    /*--- Density part of the -2/3 rho k stress, with k held fixed. The stress uses the mean density, so i and j
     get the same entries (the velocity part of the energy term is in the "non-symmetric" terms above). ---*/
    if(tkeInStress) {
      const Double dkTerm = area * turb_ke / 3.0;
      for (size_t iDim = 0; iDim < nDim; ++iDim) {
        jac_i(iDim+1,0) += dkTerm * unitNormal(iDim);
        jac_j(iDim+1,0) += dkTerm * unitNormal(iDim);
      }
      const Double projVel = dot(avgV.velocity(), unitNormal);
      jac_i(nDim+1,0) += dkTerm * projVel;
      jac_j(nDim+1,0) += dkTerm * projVel;
    }
  }

  /*!
   * \overload Average primitives if not provided yet.
   */
  template<class PrimVarType, class... Ts>
  FORCEINLINE void viscousTerms(const Int& iEdge,
                                const Int& iPoint,
                                const Int& jPoint,
                                const CPair<PrimVarType>& V,
                                Ts&... args) const {
    PrimVarType avgV;
    for (size_t iVar = 0; iVar < PrimVarType::nVar; ++iVar) {
      avgV.all(iVar) = 0.5 * (V.i.all(iVar) + V.j.all(iVar));
    }

    /*--- Continue calculation. ---*/
    viscousTerms(iEdge, iPoint, jPoint, avgV, V, args...);
  }

  /*!
   * \overload Compute the i-j vector if not provided yet.
   */
  template<class PrimVarType, class... Ts>
  FORCEINLINE void viscousTerms(const Int& iEdge,
                                const Int& iPoint,
                                const Int& jPoint,
                                const PrimVarType& avgV,
                                const CPair<PrimVarType>& V,
                                const CVariable& solution_,
                                const CGeometry& geometry,
                                Ts&... args) const {

    const auto vector_ij = distanceVector<nDim>(iPoint, jPoint, geometry.nodes->GetCoord());

    /*--- Continue calculation. ---*/
    viscousTerms(iEdge, iPoint, jPoint, avgV, V, solution_, vector_ij, geometry, args...);
  }
};

/*!
 * \class CCompressibleViscousFlux
 * \ingroup ViscDiscr
 * \brief Decorator class to add viscous fluxes (compressible flow, ideal gas).
 */
template<size_t NDIM>
class CCompressibleViscousFlux : public CCompressibleViscousFluxBase<NDIM, CCompressibleViscousFlux<NDIM> > {
public:
  static constexpr size_t nPrimVar = NDIM+9;
  using Base = CCompressibleViscousFluxBase<NDIM, CCompressibleViscousFlux<NDIM> >;
  using Base::gamma;
  using Base::gasConst;
  using Base::prandtlTurb;

  /*!
   * \brief Constructor, initialize constants and booleans.
   */
  template<class... Ts>
  CCompressibleViscousFlux(Ts&... args) : Base(args...) {}

  /*!
   * \brief Compute the thermal conductivity.
   */
  template<class PrimitiveType>
  FORCEINLINE Double thermalConductivity(const PrimitiveType& V) const {
    return V.thermalCond() + V.cp() * V.eddyVisc() / prandtlTurb;
  }

  /*!
   * \brief Compute Jacobian of the energy flux, except the part due to the work of viscous forces.
   */
  template<size_t nVar, size_t nDim, class PrimitiveType, class VariableType>
  FORCEINLINE VectorDbl<nVar> energyJacobian(const PrimitiveType& V,
                                             const MatrixDbl<nDim,nVar>& dtau,
                                             const Double& thermalCond,
                                             const Double& area,
                                             const Double& dist_ij,
                                             const Int& iPoint,
                                             const Int& jPoint,
                                             const VariableType&) const {
    Double vel2 = 0.5 * squaredNorm<nDim>(V.velocity());
    Double phi = (gamma-1) / V.density();
    /*--- With SST the total energy contains k, held fixed: R dT/drho = phi (|u|^2/2 - k) - p/rho^2. ---*/
    Double tke = 0.0;
    if (this->tkeInEnergy) {
      tke = 0.5 * (gatherVariables(iPoint, this->turbVars->GetSolution()) +
                   gatherVariables(jPoint, this->turbVars->GetSolution()));
    }
    Double RdTdrho = phi*(vel2-tke) - V.pressure() / pow(V.density(),2);
    Double condOnRd = thermalCond / (gasConst * dist_ij);
    Double contraction = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      contraction += dtau(iDim,0) * V.velocity(iDim);
    }
    VectorDbl<nVar> dEdU;
    dEdU(0) = area * (condOnRd * RdTdrho - contraction);
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      dEdU(iDim+1) = area * (dtau(iDim,0) - condOnRd*phi*V.velocity(iDim));
    }
    dEdU(nDim+1) = area * condOnRd * phi;

    return dEdU;
  }
};

/*!
 * \class CGeneralCompressibleViscousFlux
 * \ingroup ViscDiscr
 * \brief Decorator class to add viscous fluxes (compressible flow, real gas).
 */
template<size_t NDIM>
class CGeneralCompressibleViscousFlux : public CCompressibleViscousFluxBase<NDIM, CGeneralCompressibleViscousFlux<NDIM> > {
public:
  static constexpr size_t nPrimVar = NDIM+9;
  static constexpr size_t nSecVar = 4;
  using Base = CCompressibleViscousFluxBase<NDIM, CGeneralCompressibleViscousFlux<NDIM> >;
  using Base::prandtlTurb;

  /*!
   * \brief Constructor, initialize constants and booleans.
   */
  template<class... Ts>
  CGeneralCompressibleViscousFlux(Ts&... args) : Base(args...) {}

  /*!
   * \brief Compute the thermal conductivity.
   */
  template<class PrimitiveType>
  FORCEINLINE Double thermalConductivity(const PrimitiveType& V) const {
    return V.thermalCond() + V.cp()*V.eddyVisc()/prandtlTurb;
  }

  /*!
   * \brief Compute Jacobian of the energy flux, except the part due to the work of viscous forces.
   */
  template<size_t nVar, size_t nDim, class PrimitiveType, class VariableType>
  FORCEINLINE VectorDbl<nVar> energyJacobian(const PrimitiveType& V,
                                             const MatrixDbl<nDim,nVar>& dtau,
                                             const Double& thermalCond,
                                             const Double& area,
                                             const Double& dist_ij,
                                             const Int& iPoint,
                                             const Int& jPoint,
                                             const VariableType& solution) const {
    Double vel2 = squaredNorm<nDim>(V.velocity());
    Double contraction = 0.0;
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      contraction += dtau(iDim,0) * V.velocity(iDim);
    }

    auto secVar_i = gatherVariables<nSecVar>(iPoint, solution.GetSecondary());
    auto secVar_j = gatherVariables<nSecVar>(jPoint, solution.GetSecondary());

    Double dTdrho_e = 0.5 * (secVar_i(2) + secVar_j(2));
    Double dTde_rho = 0.5 * (secVar_i(3) + secVar_j(3)) / V.density();

    Double condOnDist = thermalCond / dist_ij;
    Double dTdrho = dTdrho_e + dTde_rho*(vel2-V.enthalpy()+V.pressure()/V.density());

    VectorDbl<nVar> dEdU;
    dEdU(0) = area * (condOnDist * dTdrho - contraction);
    for (size_t iDim = 0; iDim < nDim; ++iDim) {
      dEdU(iDim+1) = area * (dtau(iDim,0) - condOnDist*dTde_rho*V.velocity(iDim));
    }
    dEdU(nDim+1) = area * condOnDist * dTde_rho;

    return dEdU;
  }
};
